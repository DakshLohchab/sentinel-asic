# SENTINEL 1.2 · Can a sleeping listener keep up?

## Decision in one page

**Stop at Phase 1.2. The listener stays quiet by missing most commands.** At a fixed setting selected on calibration audio, the primary CNN detected **71 of 330 clean GO commands (21.5%)** and **17 of 330 at 10 dB (5.2%)**. Each primary condition required at least 314 hits. Continuous and gated FP32 emitted identical wake timestamps on every new profile, including the GO-removed twins. The gate stayed awake through nearly all noisy input.

**Keep the continuous clock and the verified cache as software references. Retire this recognizer and gate combination as a deployment candidate.** No evidence supports spending a hardware budget on this operating point. All three seeds failed. The next decision is whether to authorize another software study of low-rate word discrimination with fresh speakers and real room recordings. Any redesign informed by these results needs a new independent holdout.

|Primary seed 7319|Verdict|Evidence|
|---|---|---|
|Proposed recognition range|FAIL both arms|21.5%, 10.9%, 5.2% recall. Worst negative profile 0.1/h.|
|Original contract|FAIL both arms|222/1,650 (13.45%) on the legacy timelines and 4 wakes in 10 h of legacy dense input.|
|Negative point estimate and Poisson upper bound|PASS on new benchmark only|Each ten-hour profile has 0 or 1 wake. Upper rates 0.300 or 0.474/h under the Poisson assumption.|
|Independent confidence|INCOMPLETE|Speaker-clustered intervals below. Previously viewed sources, repeated clips and few noise recordings limit generalization.|
|Gating loss|0 percentage points observed, FAIL quality condition|No lost or gained IDs. Both arms fail recall.|
|Timing|FAIL serialized estimate|144.49 ms cold versus 128 ms available. Physical timing unknown.|
|CNN reuse|PASS parity checks, FAIL quality-qualified saving|526,368 MACs cold and 97,440 warm, including the head.|
|≥30% matched spectral reduction|FAIL|Zero incremental FFT saving over computing each required frame once on the identical active schedule.|
|INT8 sensitivity|FAIL recovery at 20 dB on development|Simulated PTQ lost 3/191 there. One recovery trial still lost 2/191 and degraded 10 dB. No integer implementation tested.|
|SG13G2 hardware plausibility|INCOMPLETE|RAM, power, timing and fit including the 5 mm² die and padframe remain unverified.|

The branch preserves the [training history](v2/7319/history.json), [checkpoint](v2/7319/model.pt), [calibration curve](v2/7319/curve.json), [lock](v2/7319/lock.json), [event and workload evidence](v2/7319/confirmed.json.gz), [profile table](v2/profiles.csv) and [development comparisons](v2/DEVELOPMENT.md). Only 7319 is primary. Synthetic work below documents prior engineering checks.

![Calibration tradeoff and locked recall](v2/performance.png)

## Speech Commands V2 results

Training used all 81,737 broad negative paths. Selection on development retained epoch 50. Calibration then tried 77 policies with ten hours each of silence, noise, sparse, burst and dense negatives. The feasible leader used **single log odds ≥6**, release below −2 and 256 ms refractory. Calibration hits were 43/181, 32/181 and 23/181 with at most 0.2 wakes/h. Even the most permissive result by minimum primary recall gave only 135/181 in its weakest condition and up to 355.2 wakes/h. No final labels were used to make that choice.

### Replications

All three seeds failed both contracts. The [campaign manifest](v2/campaign.json) identifies the frozen policies and evidence hashes. The arms produced identical wake lists within each seed on all 15 new streams. Replications repeat the same recordings and cannot multiply the statistical exposure. Each condition has 330 commands. Negative entries are counts per ten hours **in each profile**, in the order silence, W0, W1, W2, W3.

|Seed|Selected epoch|Clean|20 dB|10 dB|0 dB|−5 dB|Negative counts|Legacy hits / 1,650|Legacy wakes / 10 h|
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
|[7319 primary](v2/7319/lock.json)|50|71|36|17|1|0|0, 0, 1, 1, 1|222|4|
|[7320](v2/7320/lock.json)|48|71|47|11|1|0|0, 0, 0, 0, 2|215|3|
|[7321](v2/7321/lock.json)|48|69|48|18|0|0|0, 0, 0, 0, 0|211|1|

The two replications selected release below −4. All seeds selected high 6 and 256 ms refractory. The session interrupted seed 7321 during confirmation. Its [first attempt](v2/7321/interrupted-attempt.json) produced no scored artifact. The replacement used the identical nine input files and [same lock](v2/7321/attempt.json), with no retraining, recalibration or inspection of partial results. The runner reused both completed seeds. There is one completed evaluation per seed.

### Locked commands for the primary seed

The timestamp window runs from estimated word end through +512 ms. The arms agree event by event. Intervals resample 124 GO speakers 2,000 times, keeping each speaker’s repeated conditions together. The paired differences and their resampled intervals are zero on this set. Zero observed hits cannot rule out rare successes.

|Condition|Hits / 330|95% recall interval|Misses|Extras|Median / p95 after end, ms|Hits shifting end −80 / +80 ms|Hits at estimated interrupt|
|---|---:|---:|---:|---:|---:|---:|---:|
|Clean|71|16.3–27.0%|259|7|124 / 237|75 / 53|74|
|20 dB|36|6.8–15.8%|294|3|122 / 264|39 / 28|37|
|10 dB|17|2.5–8.3%|313|1|133 / 226|18 / 14|18|
|0 dB|1|0–0.96%|329|1|75 / 75|2 / 0|1|
|−5 dB|0|0–0%|330|0|—|0 / 0|0|

Onset-relative medians were 444, 433, 428 and 895 ms for the four conditions with hits. The serialized model can move early extras into the valid window. It never backdates a decision. Saturating PCM continuous hits were 71/37/16/1/0. Full-scale excursions rose from 15,337 of 26,880,000 clean samples to 476,430 at −5 dB. Per-event local SNR can depart from the minute-level target. All GO-removed twins gave zero wakes. The untouched legacy benchmark scored 91/82/46/3/0 at the same cutoff with its original insertion rule. These benchmarks measure different events.

**Where recognition failed.** Of 1,650 new condition placements, 125 matched, 1,512 never reached the cutoff in the allowed interval and 13 were suppressed during disarm. All had a scheduled view. In clean audio, ID 0 ended at 1.700 s. Its first eligible score was at 1.792 s and the best score in time was 3.82, below 6. ID 2 ended at 8.4005 s and woke at 8.448 s, 47.5 ms later. Best score 8.07. These are estimated acoustic ends. The endpoint audit and the ±80 ms shifts illustrate uncertainty, far too small to explain the shortfall.

### Negative exposure and cost

Each row below has its own ten hours. W0 excludes silence. FFT and MAC columns count the gated selective schedule, including replay. MACs exclude the level detector, FFT, Mel bank, normalization, decoding and memory. Continuous on each row uses 281,243 ticks, 2,249,999 FFTs and 27.405 billion CNN MACs on this schedule.

|Profile|Placements / distinct paths|Wakes|Wakes / 1,000 placements|Active ticks|Cold starts|FFTs|Billion MACs|
|---|---:|---:|---:|---:|---:|---:|---:|
|Absolute silence|0|0|—|0|0|0|0|
|W0 background|0|0|—|281,243|1|2,249,999|27.405|
|W1 sparse|3,600 / 3,600|1|0.278|281,243|1|2,249,999|27.405|
|W2 bursts|12,000 / 8,638|1|0.083|273,148|687|2,222,969|26.910|
|W3 dense|22,200 / 8,638|1|0.045|281,243|1|2,249,999|27.405|

[Reconstructed context](v2/7319/negative_context.json) places the W3 false wake at 23,868.288 s. TWO ended at 23,868.086 s, about 202 ms earlier. W1 also contained TWO at its wake and W2 contained DOWN. These are temporal associations. No one word is proven causal. Resampling ten one-hour blocks gave a descriptive 95% range of 0–0.3/h on each speech profile. A zero-event bootstrap is degenerate. Block resampling cannot create new recordings or justify a room-level guarantee.

The silence stream wrote 576 million samples to the raw ring without invoking the spectral path. On W0, W1 and W3 one edge held the listener active for 2,249,999 of 2,250,000 frames. W2 saved only 1.2% of FFTs and 1.8% of CNN MACs. Active speech occupied about 4.1%, 13.4% and 25.9% of W1–W3. Quiet gaps in speech were rarely quiet enough for the gate. On clean commands the gate used 46,417 versus 104,999 FFTs, with 279 starts. This schedule difference cannot count toward the matched spectral target.

On W3 the same number of full R4 calls costs 31.76 billion MACs. Each selective cold start missed its first serialized deadline. There were no modeled drops, peak FIFO depth two. Continuous CNN costs in these tables are schedule estimates applied to actual ticks. The gated path counted live cache updates. No power measurement was made. Keep NSSE and mean/std rejection disabled.

The supplied 19 February 2027 deadline could not be rechecked at the [SMACD challenge](https://smacd-conference.org/authors/open-source-design-challenge) because the proxy returned 403. Treat the schedule as high risk. Python alone cannot satisfy physical implementation or clean DRC/LVS requirements. No later phase was started.

## Historical reconstruction

[Event times](events.csv.gz), [paired insertion IDs](twins.csv.gz), [audit](audit.json) and [old evidence fingerprints](base.sha256). All counts here use recordings already viewed, purely for regression. Each row uses the same saved R4 7319 scores. Each target condition has 330 insertions. Legacy matching takes the oldest unassigned insertion 0.20–1.95 s before a wake, inclusive.

|Rule|Clean|20|10|0|−5|Hits|False / 10 h|
|---|---:|---:|---:|---:|---:|---:|---:|
|Frozen pair|57|43|19|0|1|120|29|
|Same single|155|142|104|27|8|436|271|
|Strict single|40|22|3|0|0|65|6|
|Probability .41|244|248|244|231|190|1157|6456|

The frozen log odds cutoff is 2.7827959060668945 and strict is 6.192189544439316. Both use margin ≥.75. The probability diagnostic has no margin. The archived score is GO logit minus logsumexp of both alternatives. Sigmoid recovers p_go. The margin uses only the largest other logit. Stable two-way logsumexp costs a maximum, difference, exponential, log1p and additions/subtractions per decision. No threshold was refit. Every frozen wake index matched, including negative and removed runs. The paired rule uses a previous pass within 384 ms even if suppressed, then 1.28 s cooldown. The twins had zero coincident insertion matches among all 1,650. Preserve raw recall.

```mermaid
flowchart LR
 A[1650 insertions] --> B[155 no timed tick]
 A --> C[38 no overlap]
 A --> D[932 no passing score]
 A --> E[363 no confirmation]
 A --> F[42 already assigned]
 A --> G[120 emitted hits]
```

Waterfall assigns actual hits first. For each miss test timed slots, any overlap, any passing slot, confirmed slot, unsuppressed emission, then assignment in order. No miss first fell at suppression. This diagnostic cannot identify the acoustic cause. Of 3,597 scheduled calls, 1,380 were retries. All 120 hits depended on retries. No emitted positive pair had two nonempty disjoint GO overlap sets. 1,161 insertions had a timed view with ≥90% visible. Busy edges can set a late flag and reserve a retry. Metrics recorded 1,149 dropped primary starts on targets and 8,032 on negatives. The archive lacks individual busy-edge times and the late-versus-level reason for each retry. These counts cannot identify how many late edges independently rescued a word.

The optimistic bound filters endpoints by availability of a preceding tick for pairs, then takes the earliest feasible endpoint in insertion order. Equal-width intervals allow this exchange without delaying later assignments. Unit tests compare exhaustive tiny assignments. Single/pair bounds are 1,487/912 without cooldown and 1,340/910 with cooldown. At the new end metric, legacy-length refractory alone drops the rolling ceiling to 301/330. Archived [development schedules](../phase1_1/full/m3/means.csv) at probability .41 averaged 51.43% recall for original scheduling, 68.00% for FastSlow retry64 and 97.14% rolling. Rolling also produced 464.46 extras per target-stream hour. This is a warning about score tails, separate from dedicated negative exposure.

### Four traces

* Clean insertion 6 began at sample 308845, estimated speech 314925–320525. Scores 5.267 at 324608 and 7.066 at 328704 emitted on retry, 511.19 ms after estimated end.
* Clean insertion 0 began at 14683, speech 22043–25883. The 30720 tick saw p=.7755 but z=1.2395. It failed the frozen cutoff. The next tick at 76544 was too late.
* Negative follow/893705bb_nohash_2.wav spanned 63943626–63950026. Scores 4.457 at 63959296 and 2.797 at 63963392 produced a false wake at 3997.712 s. Overlap supports inspection, not proof of causation.
* No isolated real quiet-room trace was supplied. In a generated zero-input run, 0–10 s wrote 160,000 samples, spent 625 frames idle and computed no transforms or logits.

### Sampling and uncertainty

The signed split file records 3,106 GO and 81,737 other training paths from 2,112 speakers. Reconstructing the unmined torch sampler after R4 initialization gives 130,284 GO, 130,710 speech negatives and 130,686 background draws. These covered 12,423 GO views of 3,106 sources, 16,498 of 16,500 capped others and 3,600 bed views. These are reconstructed indices. Mined draw identities were not logged. Alternate GO views shifted onset to sample 1,024, then augmentation could shift ±90 ms and erase short spans without relabeling. The additive path could exceed full scale. Exact historical per-example truncation, clipping and label audits require audio. Mining selected 825 near, 335 partial, 214 competing and 126 detector windows. Aligned AP improved .7695 to .7773. Mined AP rose from .3852 at epoch 1 to .7773 at 12, with a dip at 9. This gives no evidence of convergence at 12.

The dense archive contains 22,200 placements from 8,638 clips, 8,484 unique speech seconds and 155.18 unique noise seconds. Examples include no 839, four 821, dog 453, off 871 and follow 338. No claims for oh, ago, cargo, embedded GO, real conversation, music or varied rooms. Frozen negatives give 1.306 false wakes per thousand placements. The homogeneous independent Poisson one-sided 95% upper rate is 3.95/h for 29 in ten hours. Zero in one hour still allows 3.00/h and ten in ten allows 1.70/h. Loops and bursts undermine independence. The [prior speaker bootstrap](../phase1_1/full/summary/intervals.csv) grouped 124 speakers across repeated conditions, giving 5.69–8.86% recall. No independent recording-level confidence claim is supportable.

## Six concerns and five design changes

|Concern or change|Decision and uncertainty|
|---|---|
|1. Limited negatives|Remove the cap. Verify full broad traversal. More samples may still fail on hard words.|
|2. Label alignment|Prefer end-relative views. Keep doubtful boundaries visible. No human boundary audit yet.|
|3. Busy listener|Retire capture-relative scoring. The global clock restores opportunity only.|
|4. Confirmation starvation|Keep single and bounded voting controls. Old retry-only hits explain fragility.|
|5. False-wake calibration|Use emitted events per monitored hour. Aligned AP and .41 failed as safety proxies.|
|6. Work hidden at wake|Charge replay, overlap and queue drops. Idle duty alone overstates savings.|
|1. Continuous stronger classifier|Keep causal 2D CNN for testing. No evidence yet of a speaker advantage over R4.|
|2. More spectral detail|512/256 primary. All three frame counts tested. Resolution benefit unknown.|
|3. Rolling detector|Test both sleep settings. Broadband floor reduces synthetic latch, may hide speech.|
|4. Exact selective reuse|Keep as an alternative to padded and valid execution. Scheduling overhead still uncertain.|
|5. INT8 screening|Keep isolated floating simulation. The one triggered QAT trial failed to restore the primary counts.|

```mermaid
stateDiagram-v2
 [*] --> Idle
 Idle --> Active: two high frames
 Active --> Active: activity extends hold
 Active --> Pending: first medium
 Pending --> Active: expires after two ticks
 Pending --> Disarmed: qualifying score
 Active --> Disarmed: high
 Disarmed --> Active: release and refractory or timeout
 Disarmed --> Idle: sleep retains wake clock
 Active --> Idle: hold and votes expired
```

At 16 kHz the raw ring covers 1.024 s. First complete decision is at sample 16,384, then every 2,048 samples with no trailing padding. The level is mean absolute amplitude. Two frames above 1.55 times floor plus .0012 open the listener. The default hold is 80 frames with 32 after activity. A 625-frame watchdog only counts rollovers. A current medium must see a medium in the prior two consecutive active ticks. A low cannot trigger. Missing ticks and sleep clear votes. A wake needs a subsequent score below L and elapsed refractory to rearm, with a hard timeout at 20 ticks. Timeout may duplicate a prolonged positive. The detector continues through disarm. See [protocol](../../docs/phase1_2/PROTOCOL.md) for the stationary noise correction.

```mermaid
flowchart TD
 T[Official train] --> F[Normalize, fit, mine, estimate ranges]
 F --> D[Speaker-disjoint development selection]
 D --> C[Reserved calibration grid]
 C --> L[Hash settings, model and evidence]
 L --> X[Single locked attempt]
 X --> R[Continuous, gated, twins and workload results]
 U[45 reserved speakers] --> S[Remain unused]
```

The new matcher uses sorted ends and a sparse prefix maximum over wake indices. It maximizes hits then minimizes total delay, breaking ties by earlier last wake, end and ID. Early events remain extras. Development and calibration use distinct speakers and nonoverlapping halves of running tap, still the same recording. The test sources were historically viewed. No independent data was available.

## What reuse actually saves

[Measured shape counters](synthetic.json) · [timing and frame traces](synthetic_traces.json) · [synthetic smoke ledger](smoke/confirmed.json)

The primary frontend uses 63 complete 512-sample symmetric Hann frames with 256 hop, power, 32 unit-area Mel rows, 1e−12 floor and log2. It spans 255 nonzero input bins, 489 nonzero products or 8,224 dense products per frame. The 256/256 and 256/128 controls have 64 and 127 frames. Frequency spacing is 31.25 Hz for 512 and 62.5 Hz for 256. R4 retains its native log frontend. First primary spectrum requires 32 ms. A warm tick shares 55/63 frames and adds eight. Selective convolution saves zero FFTs relative to an equally cached frontend.

|Stage|MACs per position|Valid cold|Selective cold|Selective warm|
|---|---:|---:|---:|---:|
|Stem|3840|61|61|8|
|DS1|4992|57|29|4|
|DS2|4512|49|13|2|
|DS3|4032|33|9|2|
|DS4|7584|17|5|2|
|DS5|14208|1|1|1|

Derive dependencies by walking backward over each dilated kernel, then evaluate compact sequences aligned to the last output. Strides in original frames are 1, 2, 4, 4, 4, 8. The first warm test caught a 0.4464 discrepancy from aligning the first output. After correction the maximum over 33 random steps after five optimizer updates was below 3e−8 for selective execution. The independent gather oracle agrees at initialization. The synthetic fit also passed its first and next tick. This is numerical parity to 1e−4, with decision and reset tests. A missing index invalidates the cache.

|Execution|Cold MACs including 288 head|Warm MACs|MAC-only cold ms at 10 MHz|
|---|---:|---:|---:|
|Full padded|2467872|313632|246.79|
|Valid|1016352|313632|101.64|
|Selective|526368|97440|52.64|
|Repeated R4|112928|112928|11.29|

Padded and valid independent recomputation pay cold cost every tick. The warm column uses retained state. Network kernels total 15,192 weights, with 16,123 trainable parameters including BN and head biases. Pooling uses 96 pairwise additions and scaling. BN can fold into convolutions. ReLU, bias, memory, scheduling and the decoder are outside MAC totals. For n ticks selective work is 428928 + 97440n. It beats 112928n from tick 28. Ten seconds of isolated pulses produced episodes of 11 and 10 ticks, costing 2,904,096 versus 2,371,488 R4 MACs. Steady input produced 71 ticks costing 7,347,168 versus 8,017,888. The historical listener on its own clock used 406,202,016 MACs and 163,877 FFTs on targets plus 3,076,723,360 MACs and 1,238,405 FFTs on negatives. These exposures and frontends differ.

![Episode costs](episode.png)

### Generated workload diagnostics only

Each row is one minute of procedural input. The reduced training and calibration fixture selected reject-all. No recognition credit, threshold recommendation or useful FA estimate follows. Every continuous run has 461 decisions. The initial gate kept opening on background. The revised broadband floor reduced W0 work but the dense case lost the advantage to cold starts. In the −5 dB target fixture it processed only three ticks. Inspect missed activity before considering the shorter gate.

|Fixture|Ticks|Starts|Active frames / 3750|FFT|CNN MACs|
|---|---:|---:|---:|---:|---:|
|Silence|0|0|0|0|0|
|W0|3|1|81|79|721248|
|W1|63|7|567|889|9141216|
|W2|141|5|1181|1403|15883680|
|W3|369|35|3020|4877|50967840|
|Continuous|461|1|3750|3743|45348768|

### Storage, timing and sensitivity

|Storage item|Scale and assumptions|
|---|---|
|PCM|32 KiB for 16-bit history, 64 KiB in float. Two full independent 16-bit snapshots add up to 64 KiB.|
|Weights|60,768 bytes FP32 kernels plus 467 folded biases including head. INT8 kernels alone would take 15,192 bytes, excluding per-channel scales.|
|Layer input rings|8,256 or 3,264 float values for simple or selective, 33,024 or 13,056 bytes. Selective test copied 104,448 values out and 107,712 in over 33 steps.|
|Simultaneous boundary estimate|Input plus output plus retained rings reached 30,464 padded, 27,648 valid and 22,272 selective float values. Includes rings. Excludes framework tensors, internal depthwise scratch and oracle snapshots.|
|Frontend|512 window coefficients, 8,224 dense weights, 257 complex spectrum entries, 257 powers and 32 log outputs per frame. Additional transform scratch and twiddles depend on implementation.|
|Control|Absolute indices, validity, FIFO descriptors and graph setup still need implementation-specific accounting. Accumulation is FP32. No integer width specification.|

These are working-set components, not a proved simultaneous system peak. Cold layer scheduling uses six suffix updates per score and a backward graph at initialization. Actual addressing, instruction overhead, scratch sharing and total memory traffic remain unmeasured. CPU profile on random tensors took 183 ms per batch of 100 including backpropagation and 114 µs/window batched inference, excluding I/O and frontend. These are host times.

The estimate gives 160,000 cycles per frame, 1,280,000 per tick. A two-entry FIFO including service drops newest on overflow and charges fresh history next time. Input continues during service. Serialized DSP assumes 2,304 complex butterflies at four cycles each. Parallel uses a packed real transform with 1,024 butterflies and 257 six-cycle reconstruction terms. One independent CNN MAC engine consumes ready frames in order. Both charge 512 window operations, 771 power operations, 489 sparse products, eight cycles/log, 64 normalization cycles per frame, 240 pooling/decoder cycles per tick, 15% stall allowance and 20,000 power-up cycles. The dense Python frontend costs more than that sparse assumption. Detector and other control costs are not cycle-accurate.

|Cold estimate|Serialized ms|Parallel ms|Serialized late or dropped / 21 isolated ticks|
|---|---:|---:|---:|
|Padded|367.76|286.72|21 including 8 drops|
|Valid|200.83|123.36|2|
|Selective|144.49|68.79|2|

Selective serialized missed 3/35 burst and 1/71 steady deadlines. Parallel selective missed none in these fixtures. Rescoring two injected endpoint probes at completion kept both with selective execution and one with serialized padded. These probes are not keyword detections. See the V2 table for delayed wake rescoring.

PyTorch 2.8.0+cpu fake quantization rounds folded kernels per output channel and post-ReLU activations per layer to symmetric ±127. Floats carry dequantized cache values, network inputs, biases, sums, head output, DSP and decoder. No native integer backend was validated. Random-feature max folding drift was 2.24e−8 and fake score drift .0006075. Fake cached and recomputed outputs matched on these checks. The tiny tone run had Spearman correlation only .4203 after rounding versus .9999997 folded. This is a warning to inspect ranges, not a speech result. [Scales, saturation and development diagnostics](smoke/dev.json) and [calibration grid](smoke/curve.json) are synthetic. See V2 development evidence for the later real trigger.

## Prior offline results before V2 access

The [reproduction guide](../../docs/phase1_2/REPRODUCE.md) describes what ran. The original offline run passed 70 tests with one official manifest skip. No failed tests remain. The synthetic sampler covered all 60 broad sources, with exact epoch-boundary resume. [Lab log](../../docs/phase1_2/STATUS.md) records failures and protocol changes.

The earlier study could only exercise the pipeline on generated inputs. The V2 campaign supersedes those preliminary verdicts. The limited training context does not cover all ambiguous repeated commands. Mask damage and mined-label quality were not audited by human listeners. No separate gated cutoff was promoted or tested on confirmation. These are limits on interpretation. The locked results stand without a redesign.

## Continuation · offline execution check

**This historical rehearsal preceded the real-data verdict.** The two-epoch smoke selected reject-all, leaving actual emissions and suppression largely untested in that integrated run. A separate 12-epoch rehearsal used generated tones, three batches of 50 per epoch and one minute per negative profile. Its only purpose is to check execution and accounting. No synthetic cutoff or model transfers to V2.

[Eight matched controls](rehearsal/controls.json.gz) used 36 updates apiece with the same seed. The seven unmined arms each made 1,080 broad draws covering all 60 fixture clips. The eighth used 933 broad and 147 mined draws. It kept all 60 clips in broad coverage. Compare R4 cell versus band normalization, R4 versus CNN on a common native bank, native versus new 256/256, 256/128 versus 512/256 with different receptive fields, masking and mining. Short schedules do not establish full V2 coverage. These are implementation checks only.

The [three-seed run](rehearsal/campaign.json) exercised a single cutoff on 7319 and bounded votes on both replications. Each seed wrote a separate lock. Replay verified and reused all three. Across 15 generated streams per seed including twins and negatives, the serialized model counted 15 late continuous decisions and 102 late gated decisions per seed with zero dropped snapshots. End-relative rescoring used estimated interrupt times. Cold starts explain the deadline difference. The compressed per-seed confirmed files contain wake samples, interrupt samples, missed-event causes, episode histograms, counterfactual IDs and work. In the primary clean fixture one missed tone fell during disarm. This verifies that the logger can distinguish an inhibited wake from a low score. It tells us nothing about accuracy on spoken GO.

The campaign now checks each required negative exposure, both recognition contracts separately, absolute per-condition gating loss and the one-sided upper bounds. Synthetic records cannot qualify. No thresholds were selected from a real confirmation stream.

The offline suite passed 80 tests with one skipped manifest test. The real manifest enabled that test. The final suite also checks recovered weights, lock integrity, matching, delayed timestamps, seed coverage and the interrupted attempt. See the [verification record](../../docs/phase1_2/STATUS.md).
