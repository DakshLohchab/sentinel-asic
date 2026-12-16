# Phase 1.1 lab log

Started on codex/sentinel-phase-1-1 from 93258e41108c445f0a3bc51470c04174aa5315db, matching main. No intervening commits or local edits. Python 3.11.18, 2 CPU cores, 8 GiB RAM, original V2 data present. All evidence paths below are relative to results/phase1_1/.

| Complete | Running | Next | Blocked |
|---|---|---|---|
| M0–M6 | None | Review Phase 1.1 | No unused external corpus or native Windows host available |

## M0 · Independent audit

Hypothesis — the failure is reproducible from event clocks. Changed only the analysis, keeping the archived timelines and decisions fixed. All 31 original tests passed without skips. D matched 1,236/2,010, emitted 3,489 negative wakes and had 1,652 timed opportunities. Miss partition 339/19/29/387 matches the requested check. C alone hit five, D alone one, with 1,235 shared hits and 769 shared misses. The 3,783 full exits and 111,910 refreshes are archived counter sums. Timestamps cannot identify acoustic causes. Next, remove artificial slot effects. See audit/{audit.json,timelines.csv,opportunities.csv,pytest.txt}. Resume with python scripts/run_phase1_1.py --stage audit.

## M1 · Boundaries and reservation

Hypothesis — a continuous bed removes the slot-start cue. Changed the stimulus schedule and kept source partition rules and paired gain fixed. Legacy 1,512/4,579 mixed-stream edges occurred 32 ms after a boundary. There are no periodic slot resets in the replacement. In the first 64 s development pair at 10 dB the maximum residual after subtracting inserted GO was 2.98e-8 FS. Two samples exceeded unit magnitude and stayed floating point. Reserved before fitting 131 development, 125 calibration and 205 confirmation speakers. No independent corpus is available. See full/partitions.json and docs/phase1_1/PROTOCOL.md. Next, measure aligned classifier quality. Resume with python scripts/run_phase1_1.py --stage reserve.

## M2 · Aligned development windows

Changed masking, width, frequency coverage and temporal modeling in separate comparisons. Same 7,640 development views, 32,524 training views and fixed updates for new models. GO average precision was .538 R0, .542 R1, .563 R2, .591 R3, .601 FINE and .770 R4. R0 is an archived reference with a different training recipe. R4 versus FINE uses identical fine input. The CNN was selected. See full/m2/{aligned.csv,classes_*.json,pr_*.csv.gz,words_*.csv,epochs.csv}.

Changed only hard-negative inclusion at fixed training steps. Mined 1,500 of 6,445 training examples, including detector captures. AP rose from .770 to .777 but argmax recall fell .889 to .852. Retained the mined fit by the predeclared AP rule. Repeated initialization on identical training examples for two more seeds. These are development results only. See full/m2/{mining.csv,finalists.json}. Next, hold R4 fixed and change capture. Resume with python scripts/run_phase1_1.py --mode full --stage mine.

## M3 · Capture with one fixed model

Changed only schedule and gate, using seed 7319 R4 and P(GO) ≥ .41 on identical development streams. Legacy, rolling and new 64/128/256 ms retry opportunity fractions were .717/1/.910/.909/.903. At 128 ms a retry improved mean coverage .791 to .845. Selected 64 ms by opportunity. It reaches .891 with one-to-one assignment. The 98% target was missed. Busy time rose from .295 to .408. See full/m3/{paths.csv,means.csv,gate.json}. Next, calibrate under a negative-hour constraint. Resume with python scripts/run_phase1_1.py --mode full --stage capture.

## M4 · Wake calibration

Held each verifier and selected 64 ms gate fixed. Compared probability alone, log odds plus margin, confirmation and suppression on calibration speakers only. Seed 7319 obtained .725 recall at 506.5 negative wakes/h with the old .41 cutoff. With the one-per-hour constraint, probability and margin alone tied at .08375. Temporal confirmation increased this to .09125. Highest recall was .7575 at 1,210/h. Two negative hours make the tail uncertain. See full/m4/{comparisons.csv,curve_*.csv.gz,operating.json,monitoring.csv}. Next, hold Goertzel candidates constant for the separate cost test. Resume with python scripts/run_phase1_1.py --mode full --stage calibrate.

## M5 · Independent spectral and temporal tests

Kept archived R0, the original gate and calibration timelines identical. At shared t=.41, hits for B/C/D/E1/E4 were 410/413/408/410/412 of 800. C used 11,592 candidate bins and D 11,324 before its background cost. E1/E4 each used 11,368 before scans. Validation recall matching gives t=.42/.40/.41/.42 for C/D/E1/E4. See full/m5/{goertzel_grid.csv,cuts.json}. The initial spectral sweep ran separately before the prefix fit.

Kept the frozen R4 verifier and wake policy. Added one linear score at each of three partial durations, trained on 1,709 training-gate windows. The calibration cutoff skips 200 windows but loses 3 of 73 hits, within the preset half-point allowance. Negative rate remains 1/h. See full/m5/{early_grid.csv,frozen.json,prefix.npz}. Fourteen new tests passed. Next, charge all work on confirmation speakers and separate long negatives. Resume with python scripts/run_phase1_1.py --mode full --stage policies.

## M6 · Frozen confirmation and reporting

Hypothesis — a calibrated R4 listener might preserve useful recall at one negative wake/h. Moved only the input from calibration to confirmation, holding the gate, weights and decisions fixed. Primary hits were 57/43/19/0/1 out of 330 in each condition. Recall was 7.27% versus 9.13% on calibration, and 29 wakes occurred in 10 h versus two in 2 h. All primary hits were retry decisions. At most 912/1,650 words could satisfy the two-end timing requirement before cooldown. Removed twins had no wakes at those insertion windows and one unmatched wake. See full/m6/{metrics.csv,paired.csv.gz,sources.json} and full/summary/{pooled.csv,intervals.csv,counterfactual.csv,verifier_work.csv}.

Hypothesis — avoiding periodic sensing might make adaptive order cheaper. Held R0, gates, windows and thresholds fixed. In a quiet minute D performed 240,128 recurrence steps without classifying. B/C/E and the new gate made zero spectral or classifier calls. Across 40,800 seconds of target-present and long negative input, D/E1/E4 cost 2.36/1.40/5.39% more than C. Only C saved as much as 4.04% versus B. Validation recall matching did not fix the negative rate. See full/idle_minute.csv, full/summary/break_even.csv and full/figures/05_work.png.

Hypothesis — stopping unpromising R4 windows might save 30% of transforms. Held the primary gate, retry and full decision fixed. The partial checks saved 1.66% of FFTs and lost five hits while increasing raw reads. The negative rate remained 2.90/h. See full/m6/*_early.csv.gz and full/figures/07_prefix.png.

All three questions failed. Retire this NSSE design and preserve the controls. Short looping sources limit generalization. Wall time and operation counts cannot establish hardware power. The Linux suite passed 51 tests without skips, a fresh synthetic run completed, and 107 baseline blobs and the local original evidence checksums matched. A separate Goertzel replay agreed on counts for all nine settings. See REPORT.md, full/{pytest.txt,verification.log,confirmation.log}, and docs/phase1_1/REPRODUCE.md. Regenerate the report figures with `python scripts/run_phase1_1.py --mode full --stage plots`. Start or resume a separate reproduction with `python scripts/run_phase1_1.py --mode full --output data/reproduction`. Next action is review. No Phase 2 work has started.
