# Phase 1.6 Wide · Independent CPU investigation

**Verdict.** Moving the existing cutoffs cannot satisfy the stated protocol on these saved scores. The investigation covers the reviewed 60,141-parameter streaming winner at epoch 35. Its isolated +128 ms diagnostic is recorded as 90/103. [History](HISTORY.md) distinguishes the reviewed recipe from the older uncommitted implementations.

## Identity and reproduction

- Base revision `7a71d2ef96dc4bbe289ae20b1eab8ede243395e8`.
- SHA-256 of the intact private score archive is `f7de9875e999ef6fab6dc8ccc147fe9017bdcfab97e1e2369d990f22a9c8335d`.
- SHA-256 of the checkpoint member is `d595be36ad7b46305d3b147fdb97f8a3c5205ffe2427bc9b9b451b1ef4905d82`. This matches the review metadata. The reviewed source uses channels 12/28/56/88/128, 60,012 parameters plus a frozen-backbone completion readout of 129.
- All 18 handoff hashes passed. From the external handoff root, ran `python audit/report_evidence.py SENTINEL_results.zip ../scratch/regenerated` with assertions on. This invokes the supplied audit module. All eight output files matched the reference byte-for-byte. Kept raw per-recording evidence, original inputs, output hashes and logs private. No checkpoint was deserialized or re-inferred for this audit.
- Recalculated five operating points against p14 rollout. A separate deadline-based decoder in [test_grid.py](../../tests/p17/test_grid.py) recomputed all 1,830 × 2 combinations, including every profile and both fragment denominators. All counts agree. No policy meets even primary recall plus hourly limits.
- Independently recreated the development scenes from official V2. The 10 complete G4b hop masks and ordered target ends matched, as did every probe mask and source, context, kind, end, cut and remaining-length field where present (721 probes). This verifies the stimuli schedule and gate, without inferring identical model outputs from audio.

## Replayed decisions

Target order is clean / +20 / +10 dB. Each condition repeats the same 103 files from 77 speakers. Negative columns are one hour each in silence / W0 / W1 / W2 / W3 order. Extras are unmatched wakes summed across primary streams. Counts are identical across listening modes except where shown.

| Policy | Primary hits | Aborted / continued | Continuous FA | Fixed G4b FA | Extras |
|---|---|---|---|---|---:|
| Screen, high 5 or two votes ≥1 | 76 / 78 / 78 | 18 / 30 | 0 / 0 / 1 / 2 / 4 | 0 / 0 / 1 / 1 / 4 | 0 |
| Word 3.75 | 55 / 54 / 52 | 8 / 6 | 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 1 | 3 |
| Joint 3.75 | 59 / 58 / 57 | 8 / 6 | 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 1 | 9 |
| Word 4.75 | 33 / 34 / 38 | 1 / 1 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 |
| Joint 4.75 | 34 / 36 / 41 | 1 / 1 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 |

All rows use release −1. Joint requires completion ≥2.5. Aborted groups silence and noise by source OR. Continued uses the speech tail alone. Numerators above hold both for 103 total and 102 with nonempty estimated prefixes. One source has no estimated prefix after the historical cut. All sources stay in the evaluation. At strict joint the clean single-word result is 5/17 and overlap 0/9. Recovering only overlap cases cannot deliver 98/103.

The first ten W3 minutes miss all four wakes. They occurred at **796.416, 1473.792, 1688.064 and 3270.912 seconds**, all via two votes. The nearest estimated word endings were 475.31, 262.75, 650.88 and 445.50 ms earlier. The old direct training draw stopped at 256 ms. Temporal proximity identifies a coverage gap, without establishing what sound caused the wake.

The old joint decoder substituted −1 billion on a failed completion check, creating a synthetic release. Of 12,633 primary ticks, all 139 reaching 4.75 and all 306 reaching 3.75 already cleared 2.5. No veto among high candidates on the negative profiles, stress streams or probes either. Releasing on the actual word score restores the word-only wake times, matched IDs and extras at each cutoff in both modes. The six extra strict hits came from release state.

## What the bounds exclude

For each completion level, form all single-tick witnesses and pairs finishing one or two ticks after their first vote. The pair's available word and completion scores are the two separate minima. Allow first votes before the accepted window. Ignore disarming, collisions, reuse and gate misses for positives. This overcounts possible hits. Raising a completion cutoff to the next positive breakpoint preserves eligible positive evidence and cannot introduce new negative evidence. The no-cutoff case is included.

For each cut cohort, group independent trials by recording and maximize each kind of evidence. The corresponding cutoff must strictly exceed the second-largest source maximum because equality fires and at most one source may wake. For hourly negatives, the independent implementation slices each profile into 221-tick blocks on a 240-tick stride at offsets 0 and −120. Discard the 19 guard ticks and pairs crossing boundaries. Qualifying evidence in two retained blocks implies at least two wakes given the 20-tick timeout. Apply the stricter necessary floor across profiles and offsets. The sorted prefix maxima in [replay.py](../../sentinel/p17/replay.py) avoid the supplied audit's matrix update. The supplied second fragment calculation also sweeps the opposite set of breakpoints.

| Necessary condition alone | Clean | +20 dB | +10 dB |
|---|---:|---:|---:|
| At most one triggering source per fragment group | ≤40 | ≤41 | ≤50 |
| At most one false wake per hour per profile | ≤65 | ≤65 | ≤64 |
| Required in each mode | ≥98 | ≥98 | ≥98 |

The continuous mode is a necessary part of the protocol. The exclusion is specific to these scores, independent probe resets, matching window and decoder family. It says nothing about achievable accuracy for a retrained detector.

## Limits of the gate and audio evidence

Natural opportunities within 256 ms were 103/103, 103/103 and 102/103 at the primary levels. At 0 dB there were 87 early and 88 anywhere in the accepted interval. At −5 dB just 10 had any opportunity. The historical mixed W0 workload is separate from running-tap development noise. Saved primary ledgers show zero post-mix overflow and maximum absolute injected-bed SNR errors of 0.000772 and 0.000409 dB at +20 and +10. Interfering voices are separate. None of this is fresh confirmation.
