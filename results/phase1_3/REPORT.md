# SENTINEL Phase 1.3 · Streaming feasibility

**19 December 2026 · Do not advance.** Neither GO nor MARVIN reached the continuous streaming requirement. The weakest primary result after the one permitted correction was **29.3% for GO** and **56.3% for MARVIN**, against **95% in every primary condition**. The detector can sleep through much of the reused background. Even with the detector bypassed, the recognizer misses too many commands.

| Decision | Result | Evidence and scope |
|---|---|---|
| GO | **FAIL** | 56/191 at 10 dB after correction. At least 182/191 required. |
| MARVIN fallback | **FAIL** | 58/103 at 20 dB after correction. At least 98/103 required. |
| Independent generalization | **INCOMPLETE** | One seed, previously examined audio and repeated noise. No finalist, replication or independent confirmation. |
| Gate activity | **PASS on development** | G4 and both forms of G4b clear every 10% stationary and 30% mixed limit. |
| Gate with recognition | **FAIL** | Primary paired loss 0 pp for these three arms. Both continuous and gated quality must pass. Severe losses at −5 dB. |
| INT8 quality | **FAIL on archived control** | Actual QAT training reduced strict 10 dB matches from 18 to 7. New student and end-to-end integer deployment **INCOMPLETE**. |
| Timing at illustrative 10 MHz | **FAIL** | Reference cold start exceeds 1,280,000 cycles in both schedules. No physical validation. |
| Matched spectral work | **FAIL** | 0% reduction against the efficient same-trigger comparator. Target ≥30%. |
| Actual power | **INCOMPLETE** | No measured watts or silicon evidence. |

No word passed the prerequisite for a 25k–35k student. The [decision record](decision.json) seals the development failures. There is no selected keyword, gate or calibrated candidate. Candidate calibration, the two 10 h per-profile campaigns and seeds 7320/7321 were withheld. The archived compact model supplied a separate precision diagnostic. The legacy regression and historical noise replays use previously examined sources. None is a blind test.

![Continuous recall for each word and model, and active frames on the historical mixed workload](screen.png)

[Recognition and work by profile](profiles.csv) · [Gate counters](gates.csv) · [Policy search](policies.csv) · [Reproduction](../../docs/phase1_3/REPRODUCE.md) · [Progress log](../../docs/phase1_3/STATUS.md)

## Recognition on real V2 speech

The table counts matched commands at the audio endpoint. Each row uses one development choice across all conditions. Negatives are emitted wakes in **one hour each**, ordered silence, W0 bed, W1 sparse, W2 bursts and W3 dense. The allowed maximum is one per hour in **each** profile. GO was tested first. MARVIN was the sole fallback. SHEILA remained an ordinary competing class.

| Model and word | Clean | 20 dB | 10 dB | 0 dB | −5 dB | Negatives | High / medium |
|---|---:|---:|---:|---:|---:|---|---|
| [Reference GO](reference_go/events.json) /191 | 65 | 56 | 30 | 8 | 0 | 0, 0, 1, 1, 0 | 6 / 1.65 |
| [Reference MARVIN](reference_marvin/events.json) /103 | 58 | 57 | 57 | 49 | 23 | 0, 0, 0, 0, 0 | 8 / 1.70 |
| [Corrected GO](corrected_go/events.json) /191 | 81 | 77 | 56 | 20 | 2 | 0, 0, 1, 1, 0 | 3 / 1.00 |
| [Corrected MARVIN](corrected_marvin/events.json) /103 | 61 | 58 | 60 | 48 | 33 | 0, 0, 0, 1, 0 | 3 / 0.75 |

For the corrected model the 95% speaker bootstrap intervals (2,000 draws) in clean, 20, 10 order are GO **32.5–52.6%, 31.0–50.3%, 20.9–38.9%** and MARVIN **49.0–68.6%, 46.0–66.4%, 47.4–68.1%**. They describe this sample after selection. One-sided 95% Poisson upper limits are 3.00/h for zero and 4.74/h for one in an hour. Even zero cannot certify ≤1/h here. Correlated checks, repeating beds, speaker reuse and threshold selection further limit inference.

**Why GO failed.** At 10 dB, 121/191 never reached even the corrected medium threshold in time. Of the 70 with a crossing, 56 matched. There were two early extras, one other extra and 38 suppressed crossings. The lost/gained command counts relative to the reference are 3/19, 1/22 and 1/27 across primary conditions. Close pairs at 10 dB contributed 23/64 matches. The W1 false wake coincided with “dog” and W2 with “seven” and “two” in the available context. Context alone does not establish which word caused the wake.

**Why MARVIN failed.** On clean speech, 22/103 stayed below medium, 19 alarms preceded estimated completion and 61 matched. The correction increased clean early wakes from 15 to 19. At 10 dB it gained five IDs and lost two, with 20/34 close-pair matches. W2 contained “one” and “six” near the false alarm. Moving the annotated end by −80/+80 ms changes clean hits to 72/37, versus 82/73 for GO. Median/p95 end-to-decision delays on matched 10 dB events were 88.8/224.2 ms for MARVIN and 178.8/296.5 ms for GO. No late or duplicate extras were recorded in the corrected primary continuous streams. Suppressed crossings include repeated evidence for the same word.

**Completion remained unresolved.** At 64 ms before estimated completion the original isolated head already ranked GO first on 99/191 and MARVIN on 79/103. At +128 ms those counts were 141 and 90. After cutting each real clip 128 ms short, the original policies emitted 14 GO and 60 MARVIN alarms, increasing to 21 and 66 after correction. These are alarm counts on separate truncated-word probes. The correction improved some matches while failing to reject fragments. It also changed the operating point, so the observed difference does not isolate the head alone. See [reference probe](reference_clips.json), [correction](corrected_clips.json), [GO cuts](corrected_go/fragments.json) and [MARVIN cuts](corrected_marvin/fragments.json).

**Sensitivity.** Corrected variable-level hits were 81/71/50/17/10 and 61/57/56/38/24 in table order. Saturation in place of planned headroom produced 80/77/56/20/2 and 60/58/60/48/33. Removed twins emitted one GO alarm in the 10 dB condition and otherwise zero across both words and both models. Per-folder variable.json, sat.json and removed.json retain ledgers and timestamps. [Paired results](sensitivity.json) include scene counts, IDs and a diagnostic replay of all 229 old grid points, including 256, 384 and 1,280 ms cooldowns. None rescued the result.

**Historical comparison.** [Legacy GO](legacy.json) uses the original 0.20–1.95 s insertion rule on 330 insertions per condition. These numbers cannot be combined with the end-based screen.

| Model | Clean / 20 / 10 / 0 / −5 | Pooled | Dense false wakes / 10 h |
|---|---|---:|---:|
| [Phase 1.2 archived](../phase1_2/REPORT.md) | 91 / 82 / 46 / 3 / 0 | 222/1,650 | 4 |
| Reference | 131 / 115 / 76 / 14 / 2 | 338/1,650 | 10 |
| Corrected | 159 / 156 / 120 / 37 / 9 | 481/1,650 | 22 |

The correction’s dense result is 2.2/h. No threshold changed after the legacy replay.

## Measurement integrity and model

The [archived audit](audit.json) reproduced 71/36/17/1/0 out of 330 per gated condition. In nominal 10 dB the minimum, p05, p25, median, p75, p95 and maximum were −17.62, −5.21, 2.22, 8.13, 13.20, 17.09 and 21.94 dB. Sixty fell below zero and only 16 of 137 at or above 10 dB matched. Better amplitude control alone could not explain away the low recall. Phase 1.2 counted 82,709 generated views above unity before conversion. Both seeded mining refreshes reused the same 74 paths. Training drew 67,500 times from that pool. Mining and masks were disabled throughout the new fit.

**Source boundaries.** The original V2 SHA-256 and full waveform manifest matched. The [split record](partitions.json) contains fileset hashes, noise recording IDs and sample ranges. Official training includes 2,112 speakers and 84,843 files, including GO 3,106, MARVIN 1,710 and SHEILA 1,606. Validation supplies 131 development and 125 calibration speakers. The 205 previously examined test speakers are regression sources. The remaining 45 stayed reserved from scoring. No cross-role byte duplicates, conflicting labels or overlapping noise segments were found. Disjoint tap halves share a recording. Total original duration per half is 30.58 s. The 60.00 s pink and 95.18 s dishes tapes loop after 1,024-sample equal-power joins. A ten-hour replay is repeated exposure. Synthetic stationary sources also repeat a minute.

**Controlled construction.** Use 10 ms mean absolute level above max(0.001, 0.12 × peak) on clean audio alone. [Coverage](coverage.json) flags 22/191 GO and 19/103 MARVIN development boundaries as censored. Halving the relative threshold moved 15 and 8 ends by more than 80 ms. No human listening audit was available. All estimated spans fit at end. At +256 ms, 13 and 12 respectively retain less than 90%. Full-context recognition already fails near completion, so the allowed correction targeted premature recognition. Longer context remains untested.

For every target and distractor the foreground multiplier is 10^(dB/20) × local bed RMS / foreground RMS over that support. The bed never responds to target presence. Clean has no bed. Add distractors, fragments, transients and overlaps identically to the utterance-removed twin. Check subtraction to 1e−12 before clipping. Use one shared gain per minute pair to limit the peak to 0.98, saturate, round and clamp to signed PCM16. Log RMS, gain, censoring, background SNR, SIR, combined SINR and separately quantized component error. The latter approximates PCM impact on the components. All 4,800 GO and 4,336 MARVIN noisy placements, including distractors, passed ±0.25 dB pre-PCM. No zero-RMS exceptions. Maximum absolute component changes were 0.0031 and 0.0063 dB respectively. [Preflight](preflight.json) and [example trace](corrected_marvin/10.json.gz) retain the measurements.

**Continuous protocol.** Regenerate the candidate exclusions and positives for each word. The five 60-minute negative streams contain 0/0/360/1,200/2,220 inserted distractors with a repeating 20/10/0/−5 dB minute schedule. W0 here is the development bed. The separate 10 h mixed activity test below uses historical pink and dishes. GO is a negative for MARVIN and vice versa. Positive streams run 16 and 9 minutes per condition. The first tick follows 16,384 samples, then every 2,048 at 16 kHz. Each hour contains 28,118 complete checks after startup, 28,125 in steady state. Keep disarmed time in exposure.

Compute candidate logit minus logsumexp of all other logits. Use one high crossing or current medium plus another medium in the preceding two ticks. Reserve the next two ticks on the first medium. All selected policies have low −2, two-tick refractory, low rearm or 20-tick timeout. Match once in [end, end + 512 ms], maximizing cardinality then minimizing delay. The [preregistered search](../../docs/phase1_3/PROTOCOL.md) compares reject-all, the old threshold grid at 256 ms, high negative breakpoints and ±1 refinements in 0.05 steps near leaders. It replays events without assuming monotonicity. Best single-hit worst-condition recalls after correction were 26.2% GO and 27.2% MARVIN. Voting helped both, especially MARVIN.

**Fit.** A [62,420-parameter causal CNN](reference.pt) used a 36-way head, depthwise and pointwise operators, 63-frame receptive field, 512/256 symmetric Hann power spectra, 32 log2 Mel bands and training-only normalization. Seed 7319. AdamW, three warmup epochs to 0.003 and cosine decay to 0.00003, 24 × 200 updates × 64. Broad draws cycled without replacement across all paths by epoch nine. Across 307,200 views there were 230,400 broad draws, 38,400 partials and 38,400 bed examples. Random levels, timing, noise, silence and competing speech came from training recordings. The same 0–256 ms age and ≥90% support rule applied to every class. Ignore partial, truncated and ambiguous overlap labels. Of 233,699 supervised views, 38,400 were background. GO and MARVIN had 9,742 and 5,397 attempted speech draws including partials. Exact per-word supervised counts were not logged. Class frequency was unequal.

[Training history](reference_history.json) records 50,382 pre-headroom views above unity across speech, partial and bed, with 37,838,221 over-range samples and zero afterward. Accuracy on retained training views was 76.7%, final loss 0.838. The [single correction](corrected.pt) continued for four epochs at 0.0003. A 192-input completion head added 193 parameters and a 0.25-weighted binary loss on non-bed examples. Ignored speech supplies the incomplete/ambiguous class. Take the smaller of completion logit and word log odds. [Correction history](corrected_history.json) carries forward sampler counters. No checkpoint shopping or further corrections.

## Detector behavior

The raw PCM ring and absolute-level gate run continuously. While asleep the runtime skips all spectral, noise-spectrum, Mel and neural processing. A trigger needs two frames above 1.55 × floor + 0.0012. Hold 80 frames and extend 32 on sustained evidence. Update non-loud floor by 0.035 of the gap. G0 uses the inherited broadband rule. G1 raises toward the seventh of 63 levels if the last 48 have population CV ≤0.20. G2 uses slow upward tracking after 96 active frames. G3 prioritizes G1 then G2, using 1/8 and 1/32 of the positive gap respectively. G4 and G4b add a detector-only high-pass filter. The CNN always sees original PCM.

| Historical mixed W0, 2,250,000 frames | Active | Checks | Cold starts | FFTs incl. starts |
|---|---:|---:|---:|---:|
| G0 | 99.99996% | 281,243 | 1 | 2,249,999 |
| G1 | 48.29876% | 135,929 | 8,764 | 1,569,452 |
| G2 | 48.30324% | 135,941 | 8,764 | 1,569,548 |
| G3 | 48.29876% | 135,929 | 8,764 | 1,569,452 |
| G4 · 0.98 | 28.75796% | 80,867 | 5,063 | 925,401 |
| G4b · 63/64 float | 28.61800% | 80,471 | 5,036 | 920,748 |
| G4b · 63/64 fixed | 28.61956% | 80,476 | 5,037 | 920,843 |

[Gate-only results](gate.json) count active 16 ms frames including startup. G4 and both G4b forms were 0.00440% on pink, white and tone and 0.00436% on tap. Recorded pink/white, the second tap half and phase-shifted tone also stayed below 0.005%. Literal silence was zero. G3 failed pink at 71.55%. Dishes alone was 34.106% for G4 and 34.143% for fixed G4b. The isolated G4 [excerpts](excerpts.json) reproduce pink 2.64%, dishes 43.5467%, and the first minute of mixed W0 was 38.6667%. Only full predeclared workloads determine compliance. Corrected fixed G4b W1/W2/W3 duty was 9.62/19.76/57.85% for GO and 9.68/20.13/57.44% for MARVIN. No stationary ceiling applies to these.

On mixed W0 fixed G4b spent 599,547 frames holding, 16,627 triggering and 27,766 extending. Active bouts had median/p95/max 1.296/5.184/5.200 s. The 63-level history plus sorted copy needs 126 level slots. Search counted 142,048,637 comparisons by the implementation’s counter, about 63.1 per frame, plus list shifts and the 48-value statistics. [Reference](reference_mixed.json) and [corrected](corrected_mixed.json) policies for both words added zero forced frames or wakes on mixed W0. On corrected MARVIN at 0 dB the decoder added 16 frames including three forced checks.

**Fixed-point finding.** At 16,000 samples/s G4 adds two add/subtract operations and a multiply per sample. G4b uses three add/subtract operations and an arithmetic right shift, storing the prior input and output. The software recurrence is `((x - x_prev) << 6) + y_prev - (y_prev >> 6)` for PCM16 input. State is signed 24-bit with 21 fractional bits, saturated after signed 64-bit arithmetic. Negative shifts round down, leaving a positive bias after subtraction. [7,122 golden samples](golden.csv) and [error records](fixed.json) include impulse polarities, DC, full-scale steps and silence. Negative excitation can settle at +63 state units. Peak deviation from floating 63/64 was 0.00003004. Five more ticks and one additional start relative to floating G4b demonstrate the difference. No RTL parity claim.

**Coverage risk.** In [100-speaker probes](opportunity.json), fixed G4b gave GO 100 and MARVIN 99 opportunities per 100 on each +10 dB bed. Mixed 0 dB GO improved from G3’s 73 to 88. Opportunities only indicate a chance to decide. [Stress probes](probes.json) found adaptation during sustained harmonics, a missed quiet GO after repetition and missed commands after a level step. A higher 1.75 ratio probe remained exploratory. No threshold adjustment was needed to meet activity. G4 and both G4b forms lost and gained zero primary IDs at the same policies. At −5 dB fixed G4b preserved only 3/33 corrected MARVIN hits. The gate does not qualify for promotion.

## Precision on the archived compact control

The [1.2 seed 7319 model](../phase1_2/v2/7319/model.pt) has 16,123 parameters. [FP32](fp_control.json) and [precision runs](quantized_control.json) use new controlled GO scenes. Columns are clean/20/10 dB. Frozen uses the original single high threshold of 6. Each retuned point was chosen on the short calibration slice itself. Its accuracy is in-sample and ten minutes per negative profile makes a single wake equal 6/h.

| Arm | Frozen dev /191 | Frozen cal /181 | Retuned cal /181 | Retuned high / medium | Max score change vs FP32 |
|---|---|---|---|---|---:|
| FP32 | 35/35/18 | 42/44/14 | 100/93/87 | 5 / 3.35 | 0 |
| Folded | 35/35/18 | 42/44/14 | 100/93/87 | 5 / 3.35 | max logit 0.00000572 |
| PTQ 128 | 34/36/18 | 43/45/16 | 86/87/74 | 4.15 / 4 | 1.278 |
| PTQ 256 | 33/35/17 | 41/40/12 | 98/94/84 | 5 / 3.35 | 0.600 |
| QAT 256 | 11/15/7 | 17/12/3 | 79/71/68 | 3.316 single | 2.969 |

[Precision records](precision.json) include per-layer scales and saturation counts. Fold batch normalization, use signed per-output-channel weights and signed input in [−127,127], with nonnegative ReLU ranges [0,127] or [0,255]. Use zero point 0, maximum divided by the corresponding upper code, nearest-even rounding and clamp. Twelve train-only batches of 64 established ranges. On 128 development views no input or ReLU values exceeded those limits in 12,386,304 checks per arm. Weight range excursions are separately visible. Selective cold and warm fake-quantized cache errors were zero on the probe.

The [QAT checkpoint](control_qat.pt) followed two epochs of 100 AdamW updates at 0.00003. Loss fell from 0.646 to 0.528. Maximum final first-layer straight-through gradient was 0.539 and maximum master-weight change 0.00332. More activation levels reduced PTQ score drift but did not fix event recall. Sampling, learning and operating point all changed relative to the original training. The evidence cannot assign the old loss to signed ranges alone.

Streaming precision numbers use fake quantization. On 16 examples a separate integer oracle used quantized weights, signed int32 dot products, integer biases and floating rescaling. Across arms the largest observed accumulator magnitude was 198,473, and the largest computed bound was 3,929,759. Maximum logit differences from fake execution were 0.314/0.195/0.251 for PTQ128/PTQ256/QAT256. Floating DSP, requantization and score computation remain. Integer-only end-to-end equivalence is unverified.

## Schedule, work and interrupt times

```mermaid
flowchart TD
    A[16 kHz PCM] --> B[Raw history ring]
    A --> C[Detector-only filter and level]
    C --> D{Active or reserved tick?}
    D -->|No| E[Sleep and clear neural cache]
    E --> A
    D -->|Yes, on global tick| F{Cache valid?}
    B --> F
    F -->|Cold| G[63 causal spectra]
    F -->|Warm| H[8 new spectra]
    G --> I[Mel and selective CNN dependencies]
    H --> I
    I --> J[Word log odds and optional completion score]
    J --> K[Vote, reserve, cooldown and rearm]
    K --> D
    K --> L[Emitted wake and modeled interrupt]
    L --> M[Offline one-to-one match]
```

The raw PCM ring replay processed the first minute of clean, 10 dB, silence, W0 and W3 per model and word on G4 and fixed G4b. All wake, suppressed, cold-start and transform counts agreed with cached replay. Peak score difference was below 0.000010. Full development [GO](interrupts_go.json) and [MARVIN](interrupts_marvin.json) simulations regenerated schedules and checked the same emissions and suppression against archived scores. The ten-hour diagnostic precomputed continuous scores for comparison. Sleeping execution only consumes scores at scheduled checks.

Each warm update consumes eight new frames. Fixed G4b mixed W0 required 643,808 regular transforms plus 277,035 extra on restart, totaling 920,843 versus 2,249,999 continuous. This saves **59.1% by scheduling**. For the original reference, selective neural work was 29.94 billion versus 84.24 billion MACs. Against an efficient triggered implementation computing each required frame once, both require 920,843 transforms under the same cold-cache rule. Savings are **0%** before any quality claim. These counts omit always-on gate cost from neural MACs.

[Cycle model](cycles.json) uses actual layer dependencies, one MAC/cycle and a two-entry service queue including the running job. At 10 MHz each 128 ms deadline is 1,280,000 cycles.

| Network | Neural MACs cold / warm | Serial cycles cold / warm | Overlapped cycles cold / warm |
|---|---|---|---|
| 1.2 control | 526,368 / 97,440 | 1,463,686 / 219,224 | 696,703 / 130,604 |
| Reference | 1,458,432 / 299,520 | 2,550,390 / 455,357 | 1,747,557 / 359,014 |
| Completion | 1,458,624 / 299,712 | 2,550,615 / 455,582 | 1,747,782 / 359,239 |

For each frame allow 512 window operations, 2,304 complex butterflies × 4 cycles serial or 1,024 × 4 plus 257 × 6 packed real reconstruction in parallel, 257 × 3 for power, 489 Mel operations, 32 × 8 for logs and 64 normalization cycles. Totals 11,308 or 7,730. The parallel estimate assumes a separate front end and banked memory, overlapping each completed frame with the CNN. Charge head weights, 816 score/control cycles for 36 classes or 240 for the control, one extra comparison for completion, 15% stalls, 20,000 cold wake cycles and a continuous detector/control reservation of 16,688 cycles per tick. These allowances are illustrative.

PCM16 needs a 32 KiB ring at 32 kB/s input. Queued jobs would also need stable histories, up to two 32 KiB snapshots if copied. A 256-complex FP32 packed FFT alone needs 2 KiB scratch and 257 FP32 powers another 1,028 bytes. Reference and control dependency rings require 6,464 and 3,264 elements. At one byte per operand, two independent reads and up to one output byte write per cycle imply up to 30 MB/s at 10 MHz excluding front-end traffic. Without weight reuse the reference reads 1,458,432 weight bytes on a cold job. Buffer copying, wider intermediates, tables, physical memory conflicts and actual implementation overhead can increase the estimate.

On 100 steady reference jobs the serial/overlapped p95 were 455,357/359,014 and maxima 2,550,390/1,747,557 cycles. With isolated starts or the specified repeated bursts, p95 reached the cold maxima. Peak steady backlog was 1,270,390/467,557 cycles. No simulated drops. For corrected fixed G4b, W3 p95 and maximum both reached 2,550,615 serial and 1,747,782 parallel. Across all ten GO streams there were 4,720/2,360 late decisions and for MARVIN 4,144/2,072, with zero drops. Delaying interrupts can move premature alarms into the match window. Corrected MARVIN parallel counts became 64/61/63, which cannot repair the deadline violation or replace the primary counts. Service is a diagnostic on the requested schedule, without modeling changed decoder behavior from late feedback.

## Handoff

[Development evidence at 58d26bd](https://github.com/DakshLohchab/sentinel-asic/commit/58d26bd8a41e41ceed77ee9cb6e28fb491bdbd3b) was pushed to `codex/sentinel-phase-1-3` above [3082556](https://github.com/DakshLohchab/sentinel-asic/commit/30825560bdb65777c87bb586135276ef07e6ba67). The report follows that evidence commit on the same branch. Main remains at 4ae1659. All [389 baseline hashes](baseline.sha256) matched. The run used two CPU equivalents and 8 GiB RAM, no GPU. Training resumed from an atomic checkpoint after epoch one. All 108 tests passed with the source manifest. A separate clean archive passed 107 with one manifest-dependent skip and regenerated the three CSVs and plot byte for byte. The initial two pytest collection collisions and resolution are in the log.

**One next decision for the owner.** Decide whether to authorize a separate software study of completion timing using independently annotated full and clipped utterances from fresh speakers and independent background recordings. Measure early alarms and in-window recall at a fixed false-wake budget before considering a smaller model. The current data do not justify switching to MARVIN or committing to either filter.

The 19 February 2027 contest deadline is 62 calendar days from 19 December in India. The proposed 5 January checkpoint would leave 45 days, about 6.4 weeks. Recognition, independent data, timing and the lack of power evidence make that schedule high risk. Phase 1.3 stops here. No RTL, synthesis, physical design, submission or future job was started.
