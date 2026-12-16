# Phase 1.1 lab log

Started on codex/sentinel-phase-1-1 from 93258e41108c445f0a3bc51470c04174aa5315db, matching main. No intervening commits or local edits. Python 3.11.18, 2 CPU cores, 8 GiB RAM, original V2 data present. All evidence paths below are relative to results/phase1_1/.

| Complete | Running | Next | Blocked |
|---|---|---|---|
| M0–M1 | M2 | M3–M6 | No new external corpus available |

## M0 · Independent audit

Hypothesis — the failure is reproducible from event clocks. Changed only the analysis, keeping the archived timelines and decisions fixed. All 31 original tests passed without skips. D matched 1,236/2,010, emitted 3,489 negative wakes and had 1,652 timed opportunities. Miss partition 339/19/29/387 matches the requested check. C alone hit five, D alone one, with 1,235 shared hits and 769 shared misses. The 3,783 full exits and 111,910 refreshes are archived counter sums. Timestamps cannot identify acoustic causes. Next, remove artificial slot effects. See audit/{audit.json,timelines.csv,opportunities.csv,pytest.txt}. Resume with python scripts/run_phase1_1.py --stage audit.

## M1 · Boundaries and reservation

Hypothesis — a continuous bed removes the slot-start cue. Changed the stimulus schedule and kept source partition rules and paired gain fixed. Legacy 1,512/4,579 mixed-stream edges occurred 32 ms after a boundary. There are no periodic slot resets in the replacement. In the first 64 s development pair at 10 dB the maximum residual after subtracting inserted GO was 2.98e-8 FS. Two samples exceeded unit magnitude and stayed floating point. Reserved before fitting 131 development, 125 calibration and 205 confirmation speakers. No independent corpus is available. See full/partitions.json and docs/phase1_1/PROTOCOL.md. Next, measure aligned classifier quality. Resume with python scripts/run_phase1_1.py --stage reserve.
