# Phase 1.3 study log · UTC

2026-12-19 17:19:34. Started from clean 30825560bdb65777c87bb586135276ef07e6ba67 on codex/sentinel-phase-1-2. Remote main 4ae1659. Created codex/sentinel-phase-1-3 without merging. No AGENTS.md found. SHA-256 of owner revision 2 is 4ab0ce471dcc3ff0430cb8dc32bf6d02515aae77715bc07b1abf32a38964e573. Two CPUs, 8 GiB RAM, 1.9 GiB free. Python 3.11, torch 2.8.0+cpu, NumPy 2.2.6 and SciPy 1.15.3. No GPU. 389 baseline hashes saved.

17:22. 88 original tests passed. All three V2 locks verified and full dataset manifest and official archive matched. No cross-role waveform or word-label conflicts. Reproduced 71/36/17/1/0. Median 8.125 dB, 60 below zero and 16/137 hits at ≥10 dB. Repeated mining used 74 paths, 67,500 draws. See audit.json.

17:23:17. Step 0 passed four scoring/PCM checks and preflight on controlled GO and MARVIN development timelines. Sampler 512 views, 384 distinct broad sources, 84 views over unity before headroom, zero afterward. Config, protocol and input digests frozen. Start primary fit and gate track.
