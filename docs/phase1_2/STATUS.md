# Phase 1.2 UTC lab log, 2026-12-18

07:19:44 start on clean work = origin/main 4ae16598d8c0ed15695edf8a54142d270be6be71. New codex/sentinel-phase-1-2. Git ordered sha256sum manifest e0aad57107a3d64edc537fc7f6fb877f3480c4f6bac73728b75349d99e943fb5. No prior 1.2 or agent files found. Four CPU quota, 32 GiB RAM, 60 GiB free, no GPU. Existing suite 50 pass, one absent manifest skip in 4.99 s. No archive or audio cache. Proxy denied storage.googleapis.com and smacd-conference.org (403 including escalated HEAD/page retries). Offline replay first.
4b9d053d826d8db1fe63567be8f455da365420dd7898bdd1b79c78a84cf6d4f2  configs/phase1_2.yaml
3e3b5fe12c9b95048dc4195559936709fd9b033bf244aa8e9b19f606146eb63a  docs/phase1_2/PROTOCOL.md
07:22 A replay matched all timestamps and four expected totals. B protocol frozen. Official downloader failed after retries (403), alternate official host also 403. Proceed with deterministic fixtures.

07:24:48 C–E global clock, causal network and four executions. First selective warm comparison failed (0.4464 maximum error). Compacted convolution must align its last output to the endpoint. Corrected initial offset modulo stride. Independent operand oracle and all 33 steps now agree within 3e-8 on random FP inputs after five optimizer updates. Synthetic PTQ cache also ran. No speech inference inferred from these checks.

07:26:46 D/F added scene planning, train-only rolling crops, broad sampling, checkpointing, continuous calibration and gated closed-loop evaluation. No real fit started. Next exercise these together on procedural audio with a separate output tree.

07:30:29 First end-to-end synthetic smoke completed in 11.37 s, reject-all. Initial pytest failures were a missing seed in a lock fixture and an off-by-one expected tick in a two-frame edge test. Added tests on both sides of that edge. 67 passed, 1 skipped. Tightening the timing model to respect actual layer readiness on each incoming frame.

07:31:43 Synthetic smoke 12.05 s with development R4, PTQ, end-clock preflight and paired uncertainty. Reuse 0.02 s. Initial W0 fixture held active all 461 ticks. Protocol revision 1.1, SHA-256 f67e26b660a8b71657a7ba8d86ef3a193b560c2c1082ee82f52e01ea06fbee07. Changed only gate floor logic for a stationary broadband run. Preserved initial synthetic gate diagnostic. No real model or held-out run.

07:32:27 New smoke 8.30 s, reuse 0.022 s, synthetic lock 20a028ea5624e59cbaf321409ee30d80ca1dcef5e825735bdacdaf7721a2cbe1. W0 three ticks. W3 35 starts with 4877 transforms, worse than continuous. At −5 dB only three ticks, strong risk of gate loss. Reset test based on stationary noise now correctly slept before first tick. Preserved this behavior as a test and added a tonal component to exercise both resets. Real resume refused absent data.

07:32:59 Audit replay 0.54 s identical compressed artifacts. Profile 2.79 s, plot 0.40 s. 07:33:46 final recovery and old/new tests 70 passed in 7.06 s, one missing official manifest skip. See REPRODUCE.md for environment. Resume from repository root with .venv/bin/python -m sentinel.download && .venv/bin/python scripts/run_phase1_2.py --stage resume --output data/p12 after official access is restored.

07:38:26 UTC end of study, elapsed 18 min 42 s including implementation, troubleshooting and report. All 269 historical hashes unchanged. No live run. Real confirmation remains blocked on archive access. See results/phase1_2/REPORT.md for separate verdicts.

## Continuation 2026-12-18 UTC

17:08:12 resumed from 4d2171b. The live restricted network rejected HEAD and a range GET for the official archive, plus the conference page. No completed ranges in the preallocated partial file. The configuration tool refused a restricted two-host addition because the setup draft was already published. No network policy changed. Preserved the proposed custom domains in sentinel-network.json outside Git. Continue the independent matched controls on generated inputs.

17:11:10 matched control trial completed in 70.36 s. The final version reran the eight generated controls in 88.31 s and restored them in 2.21 s. The summaries match byte for byte. 17:13:04 synthetic campaign completed in 86.54 s with independent seed locks, confirmed reuse in 0.12 s. 17:14:14 all 80 tests passed in 22.42 s with one additional skipped official-manifest test. All 269 historical SHA-256 values still agree. No real training or confirmation. Resume after enabling the official host with .venv/bin/python scripts/run_phase1_2.py --stage campaign --output data/p12-v12 from repository root. Continuation validation elapsed 6 min 2 s.

## Network-enabled continuation, 2026-12-18 UTC

17:20:31 official GET returned 206 and bytes 0-99/2428923189. Started from clean 4d2171b and fast-forwarded to published dba5fcd on the existing branch. All 269 base digests valid. Python 3.11.18, torch 2.8.0+cpu, NumPy 2.2.6, SciPy 1.15.3, two CPUs, 8 GiB RAM, 7.5 GiB initially free. Baseline 80 passed, one dataset skip. Conference CONNECT still denied (403). 17:21 UTC launched .venv/bin/python scripts/run_phase1_2.py --stage campaign --output data/p12-v12 with the original training and exposure budgets. No valid cached ranges.

17:24:45 extraction complete, SHA-256 af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58. Frozen split and cross-role checks passed. Training 3,106 GO and 81,737 others, 2,112 speakers. Development 191/191 opportunities at 256 and 384 ms, 182 at 1.28 s. Started separate controls with --stage controls and the same output root.
17:32:24 seed 7319 epoch 6 loss 0.3391, 34,500 broad negatives, 74 training-only mined examples in pool. Controls proceeding concurrently.

17:34:28 reconnected, original campaign and controls still running. Generated ignored data/manifests/speech.csv from sentinel.data.partition. 81 tests passed in 43.90 s including the official manifest, 269 historical digests unchanged. 17:37:31 epoch 10 loss 0.26564. R4 cell and band controls peaked at 4/191 and 2/191 minimum primary dev hits, respectively. Source audit found 322 byte-distinct files among 330 test GO paths. No cross-role duplicates. Lowering the source boundary energy criterion in a diagnostic moved two of five sampled test GO endpoints by over 80 ms. Keep the registered labels unchanged and disclose uncertainty.

17:49:05 seed 7319 covered all 81,737 training negatives. Epoch 20 loss 0.20745, weakest primary dev condition 12/191. Epoch 12 leads with 15/191. Plan secondary diagnostics on aligned clips and both registered gate durations using only development data and the frozen dev policy. No changes to lock or finalist.

18:04:51 35/50 epochs complete, 165,000 broad draws and 45,000 mined. Epoch 32 minimum dev recall 24/191. Four of eight control fits complete. No calibration yet.

18:22:26 seed 7319 fit complete in about 58 min on shared CPUs, epoch 50 selected. 18:23:33 development FP32 72/61/48 of 191 each, fake PTQ 72/58/48 with identical threshold and also after development grid search. 18:26:08 separate checks found identical primary hits with both gates. Trained selective cache worst layer/logit error 3.82e-6 on four consecutive development clips. 18:26:53 launched the single conditional four-epoch software QAT check on training data due to the 3/191 loss at 20 dB. FP32 remains the predeclared primary. No final-data decisions.

18:27 UTC development diagnosis. At zero log odds 41/214 NO and 123/191 GO aligned clips scored positive. At +128 ms relative to the estimated end, 173/191 GO scored positive. These are clip probes only. Predeclare two supplemental development-only 12-epoch screens against cnn_base. First resample each fresh 100-example batch by inverse frequency with replacement. Second add weight 0.2 auxiliary 35-way loss on intact single-source speech only, remove at inference. Same training sequence with no mining and same validation grid. No promotion, change to main experiment or confirmation.

18:33:51 four-epoch QAT development result 69/59/43, same threshold after retuning, versus PTQ 72/58/48. QAT loses five hits at 10 dB versus PTQ, select PTQ as the sensitivity reference. No integer deployment claim. FP32 calibration ongoing.

18:53:49 primary FP32 calibration locked (916be97d142d02be8d05520f8e628cb6fa543139c52ccbbfc0262da3311603b9). 77 policies. Single high 6, low −2, 256 ms. Calibration 43/32/23 of 181, 0/0/0/2/1 emitted wakes in 10 h each silence/W0/W1/W2/W3. Highest minimum recall without FA constraint was 135/181 with up to 355.2 FA/h. Confirmation attempt started once. Do not recalibrate from its outputs.

19:35:52 all eight V2 controls complete in 7,844.87 s. Two supplemental 12-epoch screens finished earlier. No masks led this short development comparison at 25/191 minimum primary, mined 15/191, baseline 5/191. Inverse and auxiliary 7/191 each. No change to the frozen 50-epoch candidate. Full-resolution outcomes in v2/controls.json.gz and v2/screen.json.

20:31:52 primary locked evaluation still running. All control jobs completed. No dropped process or memory limit event. Confirmation has a single exclusive attempt marker. Wait for confirmed.json before interpreting results.

20:50:27 primary confirmation completed once, SHA-256 0f7e9dd7ec9620e1a0192719eb07ed2b6c8e21ba5a30ec4635257289bf1d3fa0. Both arms 71/36/17/1/0 hits of 330 each. Silence/W0/W1/W2/W3 emitted 0/0/1/1/1 per 10 h each. Gate active 2,249,999/2,250,000 frames on W0, W1 and W3. Both recognition contracts fail, no qualified savings. Seed 7320 began with unchanged protocol.

21:23:46 seed 7320 finished 50 epochs and dev checks. Selected FP32 69/57/46 and simulated PTQ 76/54/49 of 191. Same frozen grid and splits. Primary alone used the authorized QAT trial.

21:40:06 seed 7320 locked single 6, low −4, 256 ms. Calibration hits 42/17/18 of 181. Worst FA/h 0.2. One attempt started.

23:03:46 seed 7320 completed once. Continuous and gated 71/47/11/1/0, new W3 two wakes and other profiles zero. Original benchmark 215/1,650 and three wakes in ten hours. Both fail. Seed 7321 started.

23:35:00 seed 7321 epoch 28. Separate calibration-only simulated PTQ completed using the fixed primary model, training scales and no confirmation observations. Primary PTQ 40/30/21 at the shared and retuned cutoffs. Max FA/h 0.2. No second QAT. Five new offline checks passed with the first two archives.

23:46:21 seed 7321 completed fit and dev checks. 2026-12-19 00:02:16 UTC single high 6, low −4, 256 ms locked. Calibration 45/24/16 of 181, worst FA/h 0.6. Third exclusive confirmation attempt started, one per seed.

00:15:08 UTC reconnect after session interruption. The original process was a zombie (PID 1400, wait status 9, no cgroup OOM). It left an exclusive attempt.json for 7321 but no confirmed.json, no partial metrics or scores, no exception in stdout. Invalidate the incomplete execution only. Preserve its entire directory as data/p12-v12/seed_7321-interrupted and archive interrupted-attempt.json. Start a replacement from identical locked inputs, including the same checkpoint and calibration curve. No data-dependent changes or outcome selection. 7319 and 7320 must be reused. Recovery command .venv/bin/python -u scripts/run_phase1_2.py --stage campaign --output data/p12-v12.

00:17:02 UTC runner confirmed reuse of both completed seeds. Nine restored inputs byte-identical to interrupted directory, both attempt markers bind lock 2276925d995810cdaa90a7a36e3903a4667d097d2b9ec7539696ac699a82760e. Replacement confirmation in progress.

01:47:28 UTC 19 December 2026 seed 7321 complete. Recovery runner elapsed 5,518.10 s, original campaign start 17:21:26 UTC 18 December to final artifact 8 h 26 min 2 s including interruption. 7321 continuous and gated 69/48/18/0/0, zero emitted wakes per ten hours in each new negative profile, 211/1,650 and one false wake on legacy. Results/lock hashes are in results/phase1_2/v2/campaign.json. All three seeds fail both contracts. No unfinished training or scoring jobs.

01:49:41 UTC end of verification. 88 passed in 24.29 s, zero failures, skips or blocked tests. scripts/verify_v2.py verified all three archives, and cmp found byte-identical regenerated performance.png and profiles.csv. sha256sum -c results/phase1_2/base.sha256 --quiet succeeded on all 269 historical files. The network-enabled study including verification took 8 h 29 min 10 s from the 17:20:31 access check. No Phase 2 work. Raw speech, partial-run directory, optimizer states, caches, environment and console logs remain outside Git. Conference schedule recheck blocked by HTTP 403.
