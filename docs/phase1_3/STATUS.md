# Phase 1.3 study log · UTC

2026-12-19 17:19:34. Started from clean 30825560bdb65777c87bb586135276ef07e6ba67 on codex/sentinel-phase-1-2. Remote main 4ae1659. Created codex/sentinel-phase-1-3 without merging. No AGENTS.md found. SHA-256 of owner revision 2 is 4ab0ce471dcc3ff0430cb8dc32bf6d02515aae77715bc07b1abf32a38964e573. Two CPUs, 8 GiB RAM, 1.9 GiB free. Python 3.11, torch 2.8.0+cpu, NumPy 2.2.6 and SciPy 1.15.3. No GPU. 389 baseline hashes saved.

17:22. 88 original tests passed. All three V2 locks verified and full dataset manifest and official archive matched. No cross-role waveform or word-label conflicts. Reproduced 71/36/17/1/0. Median 8.125 dB, 60 below zero and 16/137 hits at ≥10 dB. Repeated mining used 74 paths, 67,500 draws. See audit.json.

17:23:17. Step 0 passed four scoring/PCM checks and preflight on controlled GO and MARVIN development timelines. Sampler 512 views, 384 distinct broad sources, 84 views over unity before headroom, zero afterward. Config, protocol and input digests frozen. Start primary fit and gate track.

17:25:17 UTC epoch one took 64.39 s, loss 3.113, 9,600 distinct broad paths. Reference has 62,420 parameters. Single-thread host inference took 67.55 ms for 64 examples. First five training batches took 1.57 s. Restarted from the atomic epoch checkpoint with optimizer, sampler, NumPy and torch RNG. In parallel run 600 continuous minutes per gate exposure.

17:27:47. G0/G3/G4 reproduced historical W0 ticks 281243/135929/80867 and starts 1/8764/5063. G4b float 80471 ticks and 5036 starts, fixed 80476 and 5037. No decoder extensions in this pilot. Three additional gate tests passed, including exact chunked signed shift and prefix tests. Fixed silence after a negative impulse ended at +63 Q21 units. Training resumed at epoch two, reached epoch three, loss 1.993.

17:30 UTC three streaming and cycle tests passed. Continuous chunks and future perturbation preserve the reference endpoint scores. Serialized / parallel cold estimates 2,550,390 / 1,747,557 cycles exceed 1,280,000 on the larger reference. P12 comparison 1,463,686 / 696,703 includes continuous gate overhead. Keep physical timing unverified.

17:31 UTC full 10 h synthetic pink, white, tone and development tap at G4 and both G4b variants below 0.005% duty before decoder. G3 failed pink at 71.55%. No gate threshold adjustment warranted. Only the predeclared arms enter word comparisons. Span audit 13/191 GO and 12/103 MARVIN dev sources below 90% coverage at the latest training age. All estimated spans fit at age zero. Keep the 63-frame reference for the decision, flag long-word sensitivity.

17:37:39 UTC full gate experiment completed. All three historical activity excerpts reproduced. G3 mixed GO 73/100 opportunities at 0 dB, G4b 88. GO 100/100 and MARVIN 99/100 on both beds at 10 dB for fixed G4b. The fixed probe missed a quiet GO after repetition, so activity compliance alone is insufficient. Epoch nine completed broad traversal of 84,843 paths. Two additional quantization unit checks passed. Next run both word-specific screens after epoch 24 and gate the conditional correction on early evidence.

17:39 UTC separate frozen p12 7319 FP32 check on controlled development yielded 35/35/18 of 191, at its original cutoff 6. Ten-minute diagnostic calibration profiles alone cannot qualify a model. These use the old control only and do not set a 1.3 decision threshold. The 1.3 controlled calibration and final recognition decision remains gated by development. Added a diagnostic 128 ms clipped-end negative stress stream and post-decision historical legacy replay.

17:45:10 UTC epoch 16 loss 0.9255 and 74.34% training-view accuracy, full broad coverage intact. Continue to epoch 24 without selecting on these diagnostics.

17:54:12 UTC epoch 24 finished. Loss 0.83758, training accuracy 76.70% on non-ignored labels. 4,800 updates, 230,400 broad views, 38,400 partial and 38,400 bed. Pre-headroom 50,382 affected views across all paths, zero after scaling. Started .venv/bin/python -u scripts/run_phase1_3.py resume.

17:56:24 UTC GO continuous development FAIL at 65/56/30 of 191 versus 95% required. Max rate 1/h, with one hour per profile. G4b fixed preserved primary counts. At −64 ms, GO already top-ranked for 99/191 clips and MARVIN for 79/103. Run the one prespecified completion correction if MARVIN also fails.

17:56:55 UTC MARVIN minimum primary 57/103 with zero emitted wakes per one-hour development profile. Clean 15 early wakes. Both reference screens failed. Completion correction triggered by partial speech and early alarms. Separate archived 16,123-parameter GO control selected for diagnostic PTQ and QAT only. No candidate or compact student has been promoted.

17:59:37 UTC diagnostic QAT completed two epochs × 100 updates on the archived GO control. Gradient maximum 0.539 in the final update, master weight change 0.00332. PTQ128/256 max score errors 1.278/0.600, QAT256 2.969 relative to FP32. QAT lost 11/191 development hits at 10 dB. Short separate calibration-only retuning did not rescue this control. Integer products and sums used int32 with an explicitly floating rescale. The reference correction runs independently.

18:00:53 UTC reference mixed W0 diagnostic, 600 uninterrupted minutes. Both policies yielded zero wakes and zero forced frames on G4 and G4b variants. Fixed G4b 5,037 starts, 80,476 ticks, 920,843 transforms. Savings relative to continuous are schedule-only. Matched efficient frame saving is 0%.

18:03–18:05 UTC correction finished after four epochs, 800 updates, 314.72 s. At frozen development choices GO 81/77/56 of 191, MARVIN 61/58/60 of 103. Max profile rate 1/h for each. Neither reaches 95% separately. Clipped-ending alarms rose from 14 to 21 for GO and 60 to 66 for MARVIN. Fixed G4b primary lost/gained 0/0, yet lost 30/33 MARVIN matches at −5 dB. Stop model changes and withhold selection, student, replications and independent confirmation. Started legacy and corrected mixed replays.

18:06:31 UTC regenerate produced plots and CSV. Combined pytest initially failed collection on two duplicate 1.1/1.3 test file names. Isolated the new test package, then 105 passed in 35.26 s with the corpus. Added a tracked storage note to make unpopulated V2 discoverable in clean clones and prepare before CLI audit. Remaining diagnostics are read-only on saved choices. Next commands are sensitivity, interrupts and lock after evidence verification.

18:08:18 UTC full 10 h mixed replay on the correction matched the reference schedule and emitted no forced ticks or wakes. Legacy regression scored 338/1,650 with 10/10 h dense, corrected 481/1,650 with 22/10 h dense. No retuning. All 229 original grid points per screen including 384 ms and 1,280 ms cooldowns were checked separately. Zero post-PCM errors above 0.25 dB across 4,800 GO and 4,336 MARVIN controlled noisy placements. Fixed G4b full-stream timing found 2,360 late parallel decisions across the ten GO profiles and 2,072 for MARVIN per model, zero drops. The corrected parallel cold estimate is 1,747,782 cycles. Next verify tests, development closure and report.

18:09:30 UTC evaluate and regenerate succeeded. All 108 tests passed with real V2 in 19.93 s. All 389 baseline hashes unchanged. Lock saved a non-promotion decision with 132 verified digests. Confirmation command verified this decision and withheld the candidate evaluation as intended. Next verify a clean archive, then finish the report. No further fitting or selection.

18:11:56 UTC clean archive of 58d26bd passed offline verification and regenerated identical gates.csv, profiles.csv, policies.csv and screen.png. 107 tests passed, one official-manifest test skipped without local data. Full workspace passed 108. Checked every report link to local evidence and verified the 132 decision digests again. Phase 1.3 report complete. No promotion, no independent confirmation, no hardware work. No further research command is pending. For read-only verification use .venv/bin/python scripts/run_phase1_3.py confirmation.
