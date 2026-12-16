# SENTINEL Phase 1.1 · Does measuring the background pay for itself?

**Retire the tested form of Noise-Aware Selective Spectral Escalation (NSSE).** Periodic frequency measurements kept the spectral engine working while the classifier was asleep. Moving them to the trigger removed the idle work, but the cost of the scans still exceeded the savings. Fixed Fisher ordering was cheapest among the five Goertzel policies over the complete workload.

[One-page explanation](../../docs/phase1_1/OVERVIEW.md) · [Three flowcharts](../../docs/phase1_1/FLOWS.md) · [Protocol](../../docs/phase1_1/PROTOCOL.md) · [Lab log](../../docs/phase1_1/STATUS.md) · [Commands for Linux and PowerShell](../../docs/phase1_1/REPRODUCE.md)

| Predeclared question | Result | Evidence from frozen runs |
|---|---|---|
| At least 95% GO recall and at most one false wake per negative hour at one operating point? | **FAIL** | Full R4, seed 7319, heard 120/1,650 and emitted 29 false wakes in 10 hours. |
| At least 30% less spectral work than a matched triggered full-feature control at comparable quality? | **FAIL** | Fixed C saved 4.04% over B. Periodic D saved 1.78%. Partial-window rejection saved 1.66% of R4 FFTs and lost five hits. None met the negative-hour requirement. |
| Does adaptive ordering consistently beat fixed ordering? | **FAIL** | Relative to C, D used 2.36% more recurrence steps. Trigger-only scans E1 and E4 used 1.40% and 5.39% more. Shared-threshold recall differences were −0.12, −0.30 and 0.00 percentage points. |

Comparability was fixed before testing. Require absolute recall within one percentage point of the corresponding control and at most one false wake per hour to claim a quality-qualified saving. Each cost ratio uses the same feature family, gate and exposure for both arms. The figures above are raw savings. No model qualifies for deployment.

## What ran

All M0–M6 experiments ran on two CPU cores with 8 GiB RAM and Python 3.11.18. The original [Phase 1 results](../PHASE_1_REPORT.md) came from commit `93258e41108c445f0a3bc51470c04174aa5315db`, also the starting main revision. The Phase 1.1 pipeline uses alternatives. R0 through R4 are separate classifiers. Only one selected model runs in a proposed listener. An independent experiment keeps the archived R0 model and the old gate constant to isolate the cost of estimating noise.

The confirmation run used five 960-second speech timelines, five paired GO-removed timelines and 36,000 seconds with no GO. This is 12 h 40 min of monitored input per policy. Work comparisons include the five target-present runs and the long negative run, **40,800 seconds** in total. The twins serve only as controls. The [165 rows of measurements](full/m6/metrics.csv) cover 15 settings on 11 timelines. In [pooled.csv](full/summary/pooled.csv), unprefixed event values refer to the five speech runs, negative columns to the ten hours and total columns to the combined workload. Empty fields are undefined or inapplicable.

## M0 · Reconstructing the old failure

The [offline audit](audit/audit.json) used saved counters and independently reconstructed clocks and assignments. It did no fitting. All [31 baseline tests](audit/pytest.txt) passed. The five archived D_BALANCED runs span 3.4304 h, with 1,236 hits in 2,010 GO insertions and 593 extra wakes. They report 3,783 full exits in 4,151 completed candidates and 111,910 background updates. The separate 10.0005 h negative timeline has 3,489 wakes and 308,386 updates. C and D used the same thresholds. They shared 1,235 hits and 769 misses. Five words were heard only by C and one only by D.

A **trigger** occurs at the end of the second high frame. It opens a capture if the listener is free. The 1,024 samples of history already include that frame. A **completed candidate** ends 15,360 samples, or 960 ms, after that trigger. A **classification** is one model evaluation. A candidate can need one, two or three classifications. A positive inside the 1.28 s cooldown is **suppressed**. Only an emitted software interrupt counts as a **wake**.

The original B validation F1 optimum set a threshold of 0.41 and a recall target of 66.99% for matching the other modes. At 4 or 8 bins C and D could accept with GO probability at least 0.41 and probability margin at least 0.75, or reject at most 0.05 with margin at most −0.75. Otherwise they expanded the cached features. At 16 bins the original rule used 0.41 alone. That choice allowed weak wins or even a stronger rival at the last stage.

D updates one bin on the first and every fourth eligible idle background frame to spread the cost of a 16-bin estimate. It pauses while capturing. Each bin uses a moving-average gain of 1/8. After 320 frames stale entries receive the fresh median until remeasured. At a trigger, each training Fisher score is divided by 1 + 0.8 times the bin power relative to the median. A large noise estimate lowers priority. The background update itself never calls R0.

[Reconstructed ends](audit/opportunities.csv) gave 1,652/2,010 timed opportunities. The 774 misses divide into 339 without a timed edge, 19 with only busy edges, 29 with every available decision in observed cooldown and 387 with an available decision but no wake. These are timestamp categories. They do not establish the acoustic cause of an error. In 313 hits the trigger preceded the matched insertion. Exactly 32 ms after a legacy slot boundary there were 1,512/4,579 mixed-stream edges and 5,794/13,650 negative edges. This motivated a new continuous stimulus.

## M1 · Separating data and repairing the clock

[Speaker reservations and source hashes](full/partitions.json) were committed before refitting. The official Speech Commands V2 train, validation and test groups remain separate. Hashing speaker identity split validation into development and calibration and omitted one fifth of official test speakers by hash bucket. No untouched external corpus was available. The old benchmark is a regression test. The new confirmation speakers are disjoint from Phase 1.1 training and selection but their source pool was previously exposed in Phase 1.

| Role | Speakers | GO | Other clips | Background |
|---|---:|---:|---:|---|
| Train | 2,112 | 3,106 | 81,737 | Exercise bike, miaowing, white noise |
| Development | 131 | 191 | 5,207 | First half of running tap |
| Calibration | 125 | 181 | 4,402 | Second half of running tap |
| Confirmation | 205 | 330 | 8,638 | Dishes and pink noise |
| Omitted | 45 | 72 | 1,965 | Unused |

The original partitions have distinct background recordings. The two validation subsets use nonoverlapping portions of one recording, which limits environmental diversity. Repeated confirmation SNRs reuse the same 330 GO clips from 124 GO speakers. The 10 h negative stream contains 22,200 non-target placements, 8,638 unique clips totaling 8,484.045 s and 13,562 repeats. Only 155.183 s of distinct test background was available. [Source accounting](full/m6/sources.json) distinguishes exposure from diversity.

* **Gain and SNR.** Divide signed 16-bit PCM by 32,768 and preserve clip level with 5 ms end tapers. Crossfade each looping background over 64 ms, scale to unit RMS and sum with a factor of 1/√N. Use joint speech RMS from first placement to last clip end divided by the aligned background RMS for each one- or two-word episode. An unrelated, tapered 200 ms transient is outside that reference. Interpolate background gain across gaps, returning to 0.012 at 64 s block ends, zero in clean speech. The clean condition can still contain distractors. The float mixer retained 68,368 samples above unit magnitude in the five speech trials and 238,384 in the negative trial. A saturating audio interface could alter those cases.
* **Placement and pairing.** The seeded schedule varies starts and gaps. Close words are 650–1,160 ms apart, and competing non-targets can be 120–460 ms apart. The same schedule, reference, distractors and background gains are used when GO is removed. A 10 ms mean-absolute envelope above the larger of 0.001 and 12% of its peak separately estimates onset and offset. No annotation controls inference.
* **Scoring.** Timestamps are exclusive frame ends. Discard incomplete captures at EOF. Assign each wake to the oldest unmatched insertion between 200 and 1,950 ms earlier, endpoints included. Expire older intervals first. One wake can credit only one word, even for overlapping intervals. Every unmatched wake counts as false. Suppress output strictly less than 80 frames after the last emitted wake. Buffering and monitoring continue. Latency uses emitted wakes and is measured from insertion and separately from estimated onset.

## M2 · Can the recognizer distinguish aligned words?

There is no gate, cooldown or ordering in this diagnostic. Every model saw the same 7,640 development windows. New fits used 32,524 training examples before mining, including 12,424 GO views, 16,500 other words and 3,600 backgrounds. Training used class-balanced draws, 12 epochs of 170 batches of 192, AdamW at 0.003 and training-only scaling. Development GO average precision (AP) selected the epoch and topology. R0 uses its archived recipe, so R0 versus R1 cannot isolate masking alone.

| Model | Input and classifier | Parameters | Classifier MAC/window | GO precision | Recall | AP | Inference µs/window |
|---|---|---:|---:|---:|---:|---:|---:|
| R0 | 16 × 8 plus 16 valid bits, MLP 16 | 2,371 | 2,352 | .360 | .756 | .538 | 3.9 |
| R1 | 16 × 8, MLP 16 | 2,115 | 2,096 | .333 | .847 | .542 | 5.7 |
| R2 | 16 × 8, MLP 32 | 4,227 | 4,192 | .344 | .822 | .563 | 3.4 |
| R3 | 32 × 8 Mel, MLP 32 | 8,323 | 8,288 | .374 | .805 | .591 | 3.4 |
| FINE | 32 × 64 Mel, MLP 32 | 65,667 | 65,632 | .372 | .825 | .601 | 12.6 |
| R4 | 32 × 64 Mel, temporal CNN | 4,811 | 112,928 | .502 | .889 | .770 | 16.9 |

Precision and recall use the highest class score. AP sweeps GO scores. The feature extractor uses a symmetric 256-sample Hann divided by its sum, hop 256. A real 256-point FFT produces 129 power values. Triangles between 34 HTK Mel-spaced breakpoints from 0 to 8 kHz are linear in Hz and each row sums to one. Take ln(power + 10⁻¹²), retaining 64 frames or averaging successive groups of eight. The 16-bin family takes 262,144 recurrences per complete window. The Mel family takes 64 FFTs and 264,192 dense projection MACs. Measured batch-average feature time was 224.3 and 265.5 µs/window respectively, separate from inference.

R4 uses two width-five temporal convolutions with 16 and 24 output channels, padding two and strides two then one. Each applies ReLU. Max pooling by two and then average pooling by four leave 96 inputs to the three-way output. R4 beat FINE on identical input. R2 to R3 changes frequency coverage and parameter count together.

![Aligned precision and recall](full/figures/01_recognizers.png)

The training-only [mining pass](full/m2/mining.csv) kept 1,500/6,445 high-scoring negatives, comprising 825 near-sounding words, 335 partial clips, 214 mixtures and 126 actual detector windows. With fixed update count, R4 AP improved from .770 to .777 while argmax recall fell from .889 to .852. We retained the mined fit by AP. Its [confusion matrix](full/m2/classes_R4_mined.json) shows 814/955 GO correct, 782/5,730 other words called GO and 20/955 background windows called GO. The largest [word confusion counts](full/m2/words_R4_mined.csv) were four (97), no (93) and dog (82). The other two seeds reached .781 and .804 AP. See [all per-model tables and curves](full/m2/) and [epoch history](full/m2/epochs.csv).

## M3 · How often could a listener decide?

All schedules used the same mined R4, seed 7319, and a diagnostic 0.41 probability cutoff on 140 development GO clips per condition. A timed opportunity requires a candidate end inside the match interval. Unique assignment also requires that two words cannot claim the same end. Coverage is the best fraction of estimated speech contained in a timed window, zero if none. Active time counts occupied frames, including retries.

| Schedule | Timed | Unique | Coverage | Active | Recall | Extra wakes/h in mixed speech |
|---|---:|---:|---:|---:|---:|---:|
| Original single | 71.7% | 62.0% | 62.5% | 29.5% | 51.4% | 61.1 |
| Rolling every 128 ms | 100% | 100% | 100.0% | 100% | 97.1% | 464.5 |
| New single, 128 ms history | 90.0% | 81.0% | 79.1% | 36.6% | 62.1% | 64.3 |
| New retry, 64 ms | 91.0% | 89.1% | 83.9% | 40.8% | 68.0% | 110.9 |
| New retry, 128 ms | 90.9% | 89.6% | 84.5% | 38.9% | 66.6% | 80.4 |
| New retry, 256 ms | 90.3% | 88.7% | 85.4% | 36.1% | 65.7% | 83.6 |

![Development schedules](full/figures/02_capture.png)

[By-SNR capture measurements](full/m3/paths.csv) show the cost of the causal schedules. Increasing history to 64, 128 or 256 ms leaves 960, 896 or 768 ms of post-trigger audio in the fixed 1.024 s window. The 64 ms retry path had the highest timed opportunity among the candidates and missed the 98% target. Its lead over 128 ms was one word in 700. The continuous reference reuses 56 of 64 frames at every hop and still runs inference about eight times per second.

The new gate writes every frame into a 64-frame ring and tracks mean absolute amplitude. The fast filter has gain 0.65 and the slow filter 0.035 after 24 initialization frames. Two successive fast values above 1.55 times the floor plus 0.0012 trigger a hold. Five frames below 80% of that threshold release it. After 76 held frames the gate forces 12 recovery frames with gain 0.22. A second edge during capture is counted as dropped. A dropped edge or final level above 1.25 times the floor plus 0.0012 schedules at most one retry ending 256 ms later. All incoming audio stays available in the ring. Idle processing uses no spectrum or model.

## M4 · Calibrating the actual interrupt

A score is the GO logit minus log-sum-exp of the two competing logits. The margin is GO minus the largest competing logit. Calibration swept all distinct scores plus endpoint controls using 800 GO trials and two separate negative hours. The [curves](full/m4/) include an explicit reject-all point. Only policies with the original cooldown could win. Selection maximized recall under the negative limit, then preferred fewer negative and mixed-stream mistakes.

| Seed 7319 rule | Hits / 800 | Recall | Negative wakes/h |
|---|---:|---:|---:|
| Old probability 0.41 | 580 | 72.50% | 506.5 |
| Highest recall in sweep | 606 | 75.75% | 1,210 |
| Probability only under limit | 67 | 8.38% | 0.5 |
| Log odds with 0.75 margin | 67 | 8.38% | 0.5 |
| Margin, cooldown disabled for diagnosis | 73 | 9.13% | 0.5 |
| Margin and two passing windows, cooldown retained | 73 | 9.13% | 1.0 |

![Recall versus negative wake rate](full/figures/03_calibration.png)

The [frozen primary](full/m5/frozen.json) requires log odds ≥2.782796 (rounded here), margin ≥0.75 and a previous passing end within 384 ms. The high odds cutoff already implies the required margin. The other seeds selected single decisions at 4.443296 and 6.331922, achieving 79 and 83 hits at one negative wake per hour. None could reach both goals. Two negative hours make a weak estimate of the rare-error tail. The test involved no threshold or seed reselection.

## M5 · Freezing two independent work comparisons

**Goertzel experiment.** B computes all 16 bins once. C uses fixed Fisher order. D uses periodic estimates. E1 and E4 wait for an accepted trigger, skip the most recent eight frames (128 ms), then request one or four older frames. All requested frames must have been marked idle background by the time-domain detector. Missing, busy or suspect history falls back to C. Otherwise compute all 16 powers over those frames, average and rank as in D. These flags can misclassify quiet speech. The estimator never sees a clean-source label. The same original gate, R0, masks, 4/8/16 cache and cooldown are used throughout.

Shared thresholds were 0.41, 0.75 and 0.05. A second [validation grid](full/m5/goertzel_grid.csv) varied the probability threshold to match B's 410 hits. Negative counts were a tie breaker. This matches validation recall approximately. It does not equalize false alarms.

| Policy | Shared hits / 800 | Matched threshold | Matched hits | Matched negative wakes/h |
|---|---:|---:|---:|---:|
| B | 410 | .41 | 410 | 450.0 |
| C | 413 | .42 | 410 | 440.5 |
| D | 408 | .40 | 410 | 482.0 |
| E1 | 410 | .41 | 410 | 466.0 |
| E4 | 412 | .42 | 409 | 445.0 |

**Partial-window experiment.** Train three balanced logistic regressions from the 32 means and 32 standard deviations of the available log-Mel frames. The training captures included 1,021 with GO overlap and 688 without. Score at 128, 256 and 512 ms after the trigger, including available history. Stop the primary verification if the score is below −1.85938. Leave the retry clock unchanged and allow only the full R4 model to authorize a positive. The [calibration sweep](full/m5/early_grid.csv) maximized skips while losing at most half a percentage point of recall and respecting the negative limit. It skipped 200 windows and lost three of 73 hits. Checkpoint identities, training seeds and both experiments were locked in commit `9a3b136` before confirmation.

## M6 · Frozen end-to-end results

### Recognition and time

| SNR | Hits / 330 | Misses | Recall and 95% interval | Precision | F1 | Median / p95 ms from insertion | Median / p95 ms from onset |
|---|---:|---:|---|---:|---:|---:|---:|
| Clean | 57 | 273 | 17.27% [13.65, 21.22] | 1.00 | .295 | 1,245 / 1,753 | 891 / 1,243 |
| 20 dB | 43 | 287 | 13.03% [9.43, 16.89] | 1.00 | .231 | 1,028 / 1,775 | 879 / 1,275 |
| 10 dB | 19 | 311 | 5.76% [3.49, 8.41] | 1.00 | .109 | 1,048 / 1,881 | 901 / 1,263 |
| 0 dB | 0 | 330 | 0% [0, 0] | — | 0 | — | — |
| −5 dB | 1 | 329 | 0.30% [0, 0.96] | 1.00 | .006 | 1,018 / 1,018 | 708 / 708 |
| **Pooled** | **120 / 1,650** | **1,530** | **7.27% [5.69, 8.86]** | **1.00** | **.136** | **1,055 / 1,780** | **881 / 1,260** |

Speech precision is high because there were zero extra wakes on those five relatively short speech trials. Counting the 29 false wakes in the separate ten hours gives 80.54% precision and .133 F1 for this particular mix of exposure. The primary negative rate was **2.90/h [1.94, 4.16]**. Latencies describe hits only. A missing value means no emitted hit. The −5 dB latency is one observation.

[Recall intervals](full/summary/intervals.csv) use 2,000 bootstrap draws of whole GO speakers, keeping repeated SNRs, clips and policies together. All-zero samples give a degenerate interval at 0 dB, which cannot establish zero population recall. Negative-rate intervals are exact 95% Poisson intervals conditional on the exposure. Repeated words and background loops can invalidate independence. Neither interval describes an unseen microphone or environment.

![Recall by condition for three trained seeds](full/figures/04_confirmation.png)

| Seed | Clean / 20 / 10 / 0 / −5 dB hits | Full recall | Negative wakes in 10 h | Rate and 95% interval | Hits with early rejection |
|---|---|---:|---:|---:|---:|
| 7319 | 57 / 43 / 19 / 0 / 1 | 7.27% | 29 | 2.90 [1.94, 4.16] | 115 |
| 7320 | 69 / 50 / 14 / 0 / 0 | 8.06% | 25 | 2.50 [1.62, 3.69] | 133 |
| 7321 | 60 / 37 / 11 / 0 / 0 | 6.55% | 12 | 1.20 [0.62, 2.10] | 107 |

### Where the words were lost

| Input | Timed / 330 | Unique ends | Two-end ceiling | Mean word covered | Active | Edges / busy drops | Retries |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 329 | 329 | 192 | 93.6% | 51.4% | 601 / 166 | 270 |
| 20 dB | 318 | 317 | 202 | 87.9% | 55.8% | 756 / 286 | 299 |
| 10 dB | 307 | 307 | 203 | 84.0% | 55.5% | 735 / 268 | 300 |
| 0 dB | 294 | 290 | 167 | 76.2% | 53.5% | 691 / 236 | 271 |
| −5 dB | 247 | 244 | 148 | 62.6% | 46.1% | 583 / 193 | 240 |
| **Speech** | **1,495 / 1,650** | **1,487** | **912** | **80.9%** | **52.4%** | **3,366 / 1,149** | **1,380** |
| Negative | — | — | — | — | 52.8% | 24,762 / 8,032 | 10,515 |

Even a perfect single decision could cover at most 90.12% by unique assignment. For the primary two-pass rule, restrict possible wake times to ends with a previous end within 384 ms and match them one-to-one, ignoring scores and cooldown. [This upper bound](full/summary/verifier_work.csv) falls to **912/1,650, or 55.27%**. The observed 120 hits all came from retries. The primary rule therefore depends on the gate scheduling a second look. Better classification alone cannot reach 95% on these clocks.

Of 3,366 speech edges, 1,377 had no estimated GO overlap in the prospective primary window. There were 2,217 accepted captures. On the long negative trial all 24,762 edges were unwanted, 16,730 began a capture and the rest arrived while busy. No speech edge occurred exactly 32 ms after a 64 s block boundary and two occurred exactly 32 ms after a clip insertion. Two negative edges occurred 32 ms after a block boundary. In 69/120 hits the trigger preceded insertion, consistent with captures opened by other sounds. An early trigger alone cannot establish what caused the wake.

The [paired trials](full/summary/counterfactual.csv) gave zero primary wakes inside the corresponding GO windows after removal. One unmatched wake remained on the clean twin. The target-present counts were 53/660 for close GO pairs, 6/330 after non-target speech, 46/330 after a burst and 15/330 for isolated words. An earlier word can receive credit in overlapping intervals. These counts assess the entire listener including capture timing.

### What runs before a trigger?

The [quiet-minute probe](full/idle_minute.csv) produced zero acoustic edges. The original continuous A evaluated 15,360,000 recurrence steps and made 231 classifier calls. Rolling R4 evaluated 3,744 FFT frames and made 461 calls. D refreshed 938 bins for **240,128 steps and zero classifier calls**. B, C, both E budgets and the new gate had zero recurrences, FFTs, Mel projections and classifier calls. The time-domain listener and raw buffer still operate every frame. Periodic spectral sampling is a real idle cost even without continuous inference.

### Where the Goertzel work went

All five policies completed the same 14,878 candidates, including 13,158 on the negative trial. Attribute each completed window to GO if it overlaps any estimated GO speech interval. Put other windows, including all long-negative windows, in the unwanted column. A scan is charged to its trigger, even if a later decision rejects. An unfinished scan would be charged separately. None were left here. These are retrospective accounting labels. An overlap need not produce a correct wake.

| Path | Idle steps | GO overlap incl. scans | Unwanted incl. scans | Total steps | Steps/s | Saving vs B |
|---|---:|---:|---:|---:|---:|---:|
| B | 0 | 285,212,672 | 3,614,965,760 | 3,900,178,432 | 95,593 | 0 |
| C | 0 | 265,486,336 | 3,477,078,016 | 3,742,564,352 | 91,730 | 4.04% |
| D | 92,142,848 | 263,913,472 | 3,474,653,184 | 3,830,709,504 | 93,890 | 1.78% |
| E1 | 0 | 269,053,952 | 3,525,984,256 | 3,795,038,208 | 93,016 | 2.70% |
| E4 | 0 | 278,790,144 | 3,665,559,552 | 3,944,349,696 | 96,675 | −1.13% |

![Work by trigger type](full/figures/05_work.png)

One candidate bin costs 64 × 256 = 16,384 recurrence steps. Scanning all 16 bins on one old frame costs 4,096 steps. Four frames cost a full candidate bin. The [break-even table](full/summary/break_even.csv) compares saved candidate steps to actual refresh or scan steps on each stream.

| Adaptive method vs C | Noise measurements | Fallbacks | Candidate bins avoided | Bin savings needed to cover overhead | Extra steps after savings |
|---|---:|---:|---:|---:|---:|
| D | 359,933 single bins | — | 244 | 5,623.95 | 88,145,152 |
| E1 | 13,739 scans | 1,139 | 232 | 3,434.75 | 52,473,856 |
| E4 | 13,232 scans | 1,646 | 916 | 13,232 | 201,785,344 |

D saved 3,997,696 candidate steps but spent 92,142,848 refreshing. Its net benefit was positive on clean and 20 dB alone, then negative on the other three SNRs and on the ten-hour run. E1 spent 56,274,944 steps and E4 spent 216,793,088 after triggering. E1 was cheaper than D, but neither E budget repaid its scans against C on any target-present SNR. Over 92% of C's work was on unwanted windows. Frequent non-target captures dominate this workload.

![Saved candidate work and noise overhead](full/figures/06_break_even.png)

| Policy | Hits clean / 20 / 10 / 0 / −5 | Shared recall | Extra speech wakes | Negative/h | Wakes in removed intervals | Recall-matched test hits / negative per h |
|---|---|---:|---:|---:|---:|---:|
| B | 227 / 239 / 214 / 81 / 18 | 47.21% | 136 | 398.2 | 109 | 779 / 398.2 |
| C | 229 / 239 / 214 / 81 / 18 | 47.33% | 139 | 404.3 | 109 | 768 / 389.3 |
| D | 227 / 239 / 214 / 81 / 18 | 47.21% | 143 | 403.6 | 105 | 787 / 418.2 |
| E1 | 227 / 238 / 213 / 80 / 18 | 47.03% | 142 | 408.8 | 109 | 776 / 408.8 |
| E4 | 229 / 240 / 213 / 81 / 18 | 47.33% | 142 | 408.8 | 108 | 768 / 393.9 |

The last column uses the validation-matched cutoffs. The measured work was identical at the two sets of cutoffs. At shared thresholds the paired recall differences against C, in percentage points, are D −0.12 [−0.37, +0.12], E1 −0.30 [−0.69, 0.00] and E4 0.00 [−0.25, +0.24]. At matched validation recall, D gained 1.15 points [0.55, 1.79] against C while raising the negative rate by 28.9/h. E1 gained 0.48 points [−0.12, 1.07] and E4 tied. These results do not show a stable adaptive advantage. The control's high false rate also makes a timing match weak evidence of word recognition, as the removed twins demonstrate.

### Does early rejection help the selected verifier?

The [frame audit](full/summary/verifier_work.csv) reconstructed every new FFT from the timestamps and reuse of prior frames. Attribute new frames to the requesting window, using that window's scheduled GO overlap even for a partial stop. The full path used 95,065 FFTs on GO-overlapping windows and 1,307,217 on unwanted ones. The partial path used 94,789 and 1,284,198. Neither had idle FFTs.

| Work over 40,800 s | Full R4 | Partial checks then R4 |
|---|---:|---:|
| FFTs | 1,402,282 | 1,378,987 |
| Dense Mel projection MACs | 5,788,620,096 | 5,692,458,336 |
| Full verifier calls | 30,842 | 29,428 |
| Verifier MACs | 3,482,925,376 | 3,323,245,184 |
| Partial calls / linear MACs | 0 / 0 | 55,990 / 3,583,360 |
| Raw ring sample reads | 505,315,328 | 804,929,536 |
| Feature reuse reads / new values written | 18,291,392 / 44,873,024 | 56,488,608 / 44,127,584 |

There were 194, 463 and 757 early exits at 128, 256 and 512 ms. They saved **1.66%** of transforms and projections. The primary lost four clean hits and one 20 dB hit, with zero gained. The difference was −0.30 points [−0.62, −0.06]. The negative rate remained 2.90/h. Prefix mean and standard deviation reductions add arithmetic beyond the listed linear MACs. Repeatedly fetching partial windows increased logical sample reads by 59.3%. Preserve full verification as the research reference.

![Partial window cost by condition](full/figures/07_prefix.png)

### Three observed decisions

These rows come from the [clean](full/m6/clean_early.csv.gz) and [negative](full/m6/negative_early.csv.gz) logs for the primary partial path. The [clean labels](full/m6/clean_annotations.csv.gz) and [negative labels](full/m6/negative_annotations.csv.gz) give ground truth. Times are sample positions at 16 kHz. All three gate edges were accepted from idle with 1,024 samples of history. The gate only measures amplitude. It has no class scores. The three partial scores are scalar, have no runner-up and all exceed the −1.85938 cutoff, so every example continued. At those checks the available audio lengths were 192, 320 and 576 ms including history.

| Truth and edge | Partial scores at +128 / +256 / +512 ms | State and end | GO logit | Strongest rival and logit | Margin / log odds | Decision |
|---|---|---|---:|---|---|---|
| GO inserted 308845, edge 309248 | −.127 / −.044 / −.378 | Active 324608 | 7.460 | Unknown 2.194 | 5.267 / 5.267 | Pass once |
| Same close pair | No retry prefixes | Retry 328704 | 11.248 | Unknown 4.182 | 7.066 / 7.066 | **Correct wake** |
| No GO, “follow” at 63934026, edge 63943936 | .017 / 1.611 / 2.028 | Active 63959296 | 10.480 | Unknown 6.023 | 4.457 / 4.457 | Pass once |
| Same negative capture | No retry prefixes | Retry 63963392 | 4.513 | Unknown 1.716 | 2.797 / 2.797 | **False wake** |
| GO inserted 14683, edge 15360 | −.495 / .177 / −.793 | Active 30720 | 8.240 | Unknown 7.000 | 1.239 / 1.239 | **Miss**, no retry |

The first example credits the older eligible GO of a close pair. The retry window starts 3,072 samples after the trigger, so the signed history field is −3,072 and no pretrigger samples remain. The false wake clears the odds cutoff by just 0.014. In the missed window GO had probability .775, but its odds score was too low. The second rival was small enough that margin and log odds agree to the precision shown.

### Accounting scope, storage and runtime

The Goertzel control charges one bin per 256 recurrence updates per frame and each R0 evaluation costs 2,352 classifier MACs. All paths write 652,800,000 samples to the ring. Each ranking sorts 16 values. E1/E4 read 14,878/59,512 eligibility flags and 3,517,184/13,549,568 additional raw samples, already included below. D processes each due background frame directly. Candidate rereads occur at successive classification stages even when cached bins need no new work.

| Path | Rank calls | Classifier calls | Classifier MACs | Ring sample reads | Candidate sample reads |
|---|---:|---:|---:|---:|---:|
| B | 0 | 14,878 | 34,993,056 | 243,761,152 | 243,761,152 |
| C | 0 | 43,151 | 101,491,152 | 243,761,152 | 706,985,984 |
| D | 14,878 | 43,148 | 101,484,096 | 243,761,152 | 706,936,832 |
| E1 | 13,739 | 43,128 | 101,437,056 | 247,278,336 | 706,609,152 |
| E4 | 13,232 | 43,036 | 101,220,672 | 257,310,720 | 705,101,824 |

Logical storage estimates for the new path use four bytes per float. The 64-frame raw ring needs 65,536 bytes plus 64 boolean flags. One 32 × 64 feature buffer takes 8,192 bytes, R4 parameters 19,244 bytes, full per-input scaling arrays 16,384 bytes and dense Mel weights 16,512 bytes. The three optional 65-value double vectors take 1,560 bytes. These exclude framework overhead, temporary activations and FFT scratch. Traffic counts describe algorithmic requests. The shared experimental harness can read additional raw data for simultaneous controls. The metrics retain that separate read count.

The [confirmation log](full/confirmation.log) records 270.2 s wall time for two concurrent CPU workers including twins. Joint spectral measurements sum to 269.07 s across timelines and joint verifier measurements to 218.82 s. Each worker evaluated multiple policies on shared input. These times cannot be divided into per-device energy estimates. We report Goertzel steps, FFTs, multiply-accumulates and memory traffic separately. No cross-family energy weighting was assumed.

## Verification, limits and recommendation

The [test log](full/pytest.txt) and [baseline verifier](full/verification.log) cover the original evidence and new pipeline. All 107 checked Phase 1 blobs matched the starting commit. A separate replay of all five target-present timelines reproduced hits, misses, false wakes, idle and total recurrence counts and classifier calls for all nine spectral settings and saved [wake timestamps](full/summary/spectral_latency.csv.gz). The [scripts and exact commands](../../docs/phase1_1/REPRODUCE.md) support an offline audit, synthetic smoke run, resumable full experiment and plot regeneration. Linux was exercised. Native Windows execution remains unverified.

The confirmation cohort reuses sources and the background library is short. The chosen rule depends on retry timing, and the calibration noise was especially narrow. The test results should now be treated as regression evidence. No threshold should be selected against these results. The count-based comparisons do not measure power.

**Decision.** Retire this periodic and trigger-only adaptive ranking design. Keep fixed C and full R4 as separate research controls. A future floating-point study could use more diverse non-target recordings and design the capture and confirmation rules together. The present evidence does not justify progressing to hardware. Work stops at Phase 1.1.
