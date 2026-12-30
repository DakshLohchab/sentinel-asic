# SENTINEL — Phase 1.8: Fundamental Recognition Recovery & ASIC Feasibility

**Status:** Investigation & implementation proposal complete. **Zero GPU training started. Zero repo files altered or pushed.** Awaiting owner approval before executing Step 0 / bounded GPU training.

> [!IMPORTANT]
> **Key Discovery:** Controlled replay of all recoverable score archives proves that Phase 1.7b did **not** improve fundamental MARVIN recognition — it **degraded** it in exchange for rejecting the artificial `p14` cut proxy. Baseline `p17_base_e40` already reaches **`96/103` isolated**, **`79/77/69` @ `FA≤1`**, and **`81/83/78` @ `FA≤10`**, whereas `p17b_e18_e100` drops to **`87/103` isolated**, **`71/71/70` @ `FA≤1`**, and **`76/77/78` @ `FA≤10`** (and `p17b_e15_e80` drops to **`81/103` isolated**). Even more critically, **we identified a severe feature-normalization bug** (`1e-12` digital-zero clamp inflating `front.std` to `15.4` bits, crushing active speech into `<0.9` σ) alongside **`bounds()` endpoint corruption** (`marvin/02e42bed` collapsed to `80 ms`!), **RF truncation** (`12/103` dev targets `≥768 ms`), and **cut-loss domination** (`56.4%` of total `exp18` loss at epoch 100).

---

## A. Root-Cause Investigation Report

Every root cause below is verified directly against source code, checkpoint buffers, or saved evaluation archives (not inferred solely from prior reports).

### RC-1 (Critical, Verified in Checkpoint): `1e-12` Log₂-Mel Clamp Crushes Speech Dynamic Range
- **Where:** [network.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p12/network.py#L34-L42) (`Front.forward` & `Front.fit`).
- **Evidence:** `power @ bank.T` is clamped at `1e-12` (`log2(1e-12) = -39.86` bits, i.e., `-120 dBFS`), and `front.fit()` computes per-band `mean`/`std` over training batches containing **digital-zero beds** (`30%` clean speech + silence streams).
  - Measured directly from saved checkpoints:
    - `p17_base_e40`: `mean = -16.92 / -15.66 / -13.18`, **`std = 14.80 / 15.36 / 16.93` bits**.
    - `p17b_e18_e100` & `p17b_e15_e80`: `mean = -15.30 / -13.99 / -11.66`, **`std = 14.00 / 14.44 / 15.74` bits**.
- **Consequence:** Digital silence maps to `-1.58σ`, a faint `/n/` (`rms=0.008`) maps to `+0.11σ`, a mid vowel (`rms=0.05`) maps to `+0.45σ`, and a loud vowel (`rms=0.15`) maps to `+0.66σ`. **All speech phonetic variation is compressed into `<0.9σ`**, while a digital-zero splice creates a **`1.73σ` cliff — ~13× larger than a `6 dB` formant difference (`Δ = 0.13σ`)**.

### RC-2 (Critical, Verified in Loss & History): Cut-Proxy Objective Dominates Training & Damages Recognition
- **Where:** [loss.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17b/loss.py#L13-L55), [loss.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17b/loss.py#L215-L226), `exp18/history.json`.
- **Evidence:** At epoch 100 of `exp18` (`loss = 5.19`):
  - `cut (0.41 × 2.25 = 0.923)` + `pair_rank (2.36 × 0.85 = 2.006)` = **`2.929` (`56.4%` of total loss)**, plus `CUT_CLASS=35` hijacked the 36-class auxiliary head!
  - `comp (0.10 × 0.55 = 0.055)` + `comp_hard (0.23 × 0.80 = 0.184)` = **`0.239` (`4.6%` of total loss)**.
  - Even on *training*, `exp18` ended with `peak_full_min = -3.33` and `pos = 0.61`.
- **Consequence:** `25%` of every batch (`16/64` streams) are near-identical acoustic twins of `MARVIN` labeled `0`! This drove `isolated` from **`96/103` → `80–87/103`** and `clean @ FA≤1` from **`79/103` → `63–71/103`**.

### RC-3 (Critical, Verified in Code & Data): Synthetic Step-Edge Leakage in Training Pairs
- **Where:** [p17/scenes.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17/scenes.py#L309-L312), [p17b/scenes.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17b/scenes.py#L270-L320), [p17b/scenes.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17b/scenes.py#L355-L358).
- **Evidence:** For `context == "silence"`, both `p17` and `p17b` fade the **noise bed** to **exact digital zero** at `t = end`, and `_render_probe_continued` renders on a **digital-zero bed with zero background noise**. Combined with RC-1 (`-1.58σ` digital-zero cliff), the model gets huge spurious gradients on artificial `t = end` step edges that never exist in continuous noisy evaluation.

### RC-4 (Critical, Verified in Data): Extreme Duration Failure (`<350 ms` & `≥768 ms` RF Truncation)
- **Where:** [p14/model.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p14/model.py#L48-L56) (`RF = 48 frames × 16 ms = 768 ms` per single embedding `h[t]`).
- **Evidence (`dev clean`, `n=103`):**
  - `p17_base_e40 @ c=3.375` (`79/77/69`): misses **`9/10` (`90%`) of `<350 ms`** targets and **`6/12` (`50%`) of `≥800 ms`** targets — **`15/24` (`62.5%`) of all misses!** On `450–650 ms` (`n=52`), it hits **`48/52` (`92.3%`)**.
  - `p17b_e18_e100 @ c=2.5` (`71/71/70`): misses **`9/10` `<350 ms`** and **`8/12` `≥800 ms`** — **`17/32` (`53.1%`) of all misses!**
  - Within `<650 ms`, clean target logit correlates strongly with duration (**`r = +0.419`** for `e40`, **`+0.447`** for `e15`, **`+0.377`** for `e18`).
- **Consequence:** A `768 ms` single-embedding RF physically truncates `12/103` dev `MARVIN`s (`768–1,000 ms`), and `16 ms` hop gives a `260–340 ms` utterance only `16–21` frames inside a `48`-frame context dominated by background/other words.

### RC-5 (Verified in Code & Data): `bounds()` Energy Endpoint Corruption & Train/Dev Filter Mismatch
- **Where:** [bench.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p11/bench.py#L62-L69), [p17/scenes.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17/scenes.py#L95-L114), [p17b/scenes.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17b/scenes.py#L49-L78).
- **Evidence:** `bounds()` sets `active = levels > max(0.001, 0.12 * levels.max())` on 10 ms mean-abs frames.
  - In `dev`, `marvin/02e42bed_nohash_0.wav` has **`dur = 80 ms`** (`remaining = 0` in `p14`!) and `marvin/2c727642_nohash_1.wav` has **`dur = 150 ms`**. A 2-syllable word *"MAR-VIN"* cannot be spoken in 80 ms — likely a loud transient/click collapsed `bounds()`.
  - `14/103` dev targets are `censored` (`a==0` or `b==16000`).
  - Meanwhile, `p17` training `quality()` **rejected 100%** of censored, clipped, short, and weak-tail `MARVIN`s (`p17b` exposed only `20%` via `unfiltered_full`), leaving the model under-trained on the exact edge cases tested in `dev`!

### RC-6 (Verified in Code & Data): Destructive Pooling & Loss of Phonetic Ordering
- **Where:** [p14/model.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p14/model.py#L50-L73), [p17/model.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17/model.py#L21-L23).
- **Evidence:** Frequency is strided `32 → 16 → 8 → 4 → 2` and collapsed (`mean(-1)` or `freq_proj`) into a single `96-D`/`80-D` vector `h[t]`. With no explicit sub-word/phoneme ordering supervision (`/m ɑː r v ɪ n/`), the top 100 distinct `W3` false-positive words across **every** model are `/n/`-codas (`nine`, `seven`, `one`, `learn`, `down`, `on`) and 2-syllable/vowel-adjacent words (`follow`, `forward`, `happy`, `five`, `dog`): e.g., `p17b_e18_e100`'s **#1 worst W3 FP (`+5.67`) is `happy/f34e6f44_nohash_0.wav`**, which has no `/n/` coda at all!

### RC-7 (Verified in Code): Metric & Head Mismatch (`isolated` vs. Streaming `wake`)
- **Where:** [p17/evaluate.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p17/evaluate.py#L170-L178).
- **Evidence:** `isolated()` evaluates the training-only **`aux` 36-class head** (`self.head`) at exact `bounds(x)[1] + 128 ms`, **not** the deployed binary `self.wake` head. In `p17_base_e40`, `aux` achieves **`96/103`**, while deployed `wake` only achieves **`79/77/69` @ `FA≤1`** (`17`-hit gap on clean!). In `p17b`, adding `CUT_CLASS=35` + noisy/all-kind windows to `aux` degraded even `aux` to `80–87/103`.

### RC-8 (Verified in Data): Severe `clean` Interferer Overlap & Coarse Frontend/Hop
- **Evidence:** In `dev clean`, `clean` means *no background noise bed*, **not** *no interfering speaker*. Of the `9` `overlap` targets, **`4` have `SIR < 0 dB`**: `8335f893` (`-14.09 dB`), `1e02ffc5` (`-4.82 dB`), `6a27a9bf` (`-2.27 dB`), `3aa6f4e2` (`-2.03 dB`) — plus `64e48f55` (`+0.42 dB`, censored). On `e40` clean, **`5/9` `overlap` targets miss** (`7/9` on `e18`). Even with a perfect clean-word detector, `98/103` allows at most `5` misses total across `02e42bed (80 ms)`, `2c727642 (150 ms)`, and all `4` negative-SIR overlaps!
- **What is NOT the main culprit:** Decoder suppression caused only **`0–1` missed clean hits** across all evaluated models (`late=0`, `drops=0`, `dup=0`, `early=0`, `extra=0` at `FA≤1`), and `G4b_fixed` incurred **`0.00 pp`** gate loss on `clean / +20 / +10`.

---

## B. Controlled Historical Model Comparison

**Checkpoint provenance (honest audit):**
- **Phase 1.5c & 1.5d:** Weights **not present** on disk or in Git ([HISTORY.md](file:///home/antigravity/DakshLohchab/sentinel-asic/docs/phase1_7/HISTORY.md): *"No 1.5d weights in handoff"*). Historical print only: `73/76/77` fixed hits, `24.27%` (`25/103`) aborted, `39.81%` (`41/103`) continued word-only.
- **Phase 1.6 Wide (60,141 params):** Weights **not present**; audited CPU points cited verbatim from [AUDIT.md](file:///home/antigravity/DakshLohchab/sentinel-asic/docs/phase1_7/AUDIT.md).
- **Phase 1.3 / 1.4 (`62,420` params):** Summary table cited verbatim from [results/phase1_4/historical.csv](file:///home/antigravity/DakshLohchab/sentinel-asic/results/phase1_4/historical.csv).
- **Phase 1.7 baseline (`e20/e40/e60`) & ALL Phase 1.7b (`e1..e20`, including `e5_206k` teacher):** **Full `scores.npz` + `meta.json` + checkpoints present on disk and freshly replayed under identical V2 scenes, `G4b_fixed`, `match14`, and `p14` probes.**

![SENTINEL Controlled Historical Pareto Comparison](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/49d73768-aa4a-4177-95a6-3800387c7db1/p18_pareto_frontier.png)

| Model | Params (deploy) | Provenance | `iso` (aux) | `W3 / W2 AUC` | `fAUC (sil/noi/sp)` | `FA==0` (any cuts) | `FA≤1` (any cuts) | `FA≤10` (any cuts) | `both (FA≤1, c≤1)` |
|---|---:|---|---:|---|---|---|---|---|---|
| `p1.3/1.4` | `62,420` | `historical.csv` | — | — | — | `75/72/72` (`f0`, `c62/64`) | — | — | — |
| `p1.5d` ep20 | — | Notebook print only | *(97 rpt)* | — | — | — | `73/76/77` (`c25/41` w/o gate info) | — | — |
| `p1.6 Wide` screen | `60,141` | `AUDIT.md` | `90` | — | — | — | `76/78/78` (`f4`, `c18/30`) | — | `34/36/41` (`f0, c1/1`) |
| **`p17_base_e20`** | `31,533` | Replayed `scores.npz` | `95` | `0.992 / 0.996` | `0.864/0.860/0.778` | `70/58/48` (`c7/17`) | `77/76/69` (`c13/39`) | **`82/80/77`** (`c23/56`) | `36/12/3` (`f0, c1/1`) |
| **`p17_base_e40`** | `31,533` | Replayed `scores.npz` | **`96`** | `0.994 / 0.996` | `0.869/0.864/0.800` | **`79/73/69`** (`c11/24`) | **`79/77/69`** (`c11/26`) | **`81/83/78`** (`c18/42`) | `38/25/14` (`f0, c1/1`) |
| `p17_base_e60` | `31,533` | Replayed `scores.npz` | `94` | `0.995 / 0.997` | `0.873/0.863/0.791` | `77/77/68` (`c12/22`) | `77/77/68` (`c12/22`) | `82/79/77` (`c19/42`) | `33/19/10` (`f0, c1/1`) |
| `p17b_e1_e80` | `31,533` | Replayed `scores.npz` | `86` | — | — | `56/42/41` (`c3/7`) | `69/60/64` (`c5/10`) | `77/77/76` (`c11/23`) | `19/9/5` (`f0, c0/1`) |
| `p17b_e2_e60` | `31,533` | Replayed `scores.npz` | `88` | — | — | `64/58/56` (`c7/7`) | `67/66/64` (`c8/11`) | `79/75/76` (`c18/31`) | `21/12/7` (`f0, c0/1`) |
| `p17b_e3_e60` | `29,965` | Replayed `scores.npz` | `86` | `0.994 / 0.997` | `0.912/0.883/0.870` | `42/39/27` (`c2/3`) | `72/72/66` (`c7/6`) | `80/79/75` (`c14/21`) | `25/25/14` (`f0, c1/1`) |
| `p17b_e4_e80` | `~28k` | Replayed `scores.npz` | `86` | `0.996 / 0.997` | `0.892/0.874/0.861` | `67/69/67` (`c5/11`) | `72/75/76` (`c10/16`) | `79/79/77` (`c17/22`) | `37/40/35` (`f0, c1/1`) |
| `p17b_e5_e60` | `~206k` | Replayed `scores.npz` | `91` | `0.994 / 0.996` | `0.884/0.872/0.863` | `65/66/65` (`c4/6`) | `70/67/68` (`c5/8`) | `80/77/74` (`c17/18`) | `33/23/10` (`f0, c0/1`) |
| `p17b_e13_e100` | `33,261` | Replayed `scores.npz` | `86` | **`0.997 / 0.998`** | `0.896/0.882/0.869` | `67/67/65` (`c5/8`) | `67/68/65` (`c7/8`) | `77/76/77` (`c16/25`) | `51/51/42` (`f0, c1/1`) |
| `p17b_e15_e80` | `33,261` | Replayed `scores.npz` | `81` | `0.994 / 0.996` | **`0.913/0.892/0.881`** | `53/57/49` (`c0/2`) | `70/70/65` (`c6/6`) | `78/79/77` (`c12/17`) | `46/52/43` (`f0, c0/1`) |
| **`p17b_e18_e100`** | `35,821` | Replayed `scores.npz` | `87` | `0.992 / 0.994` | `0.905/0.888/0.886` | `43/44/43` (`c0/1`) | `71/71/70` (`c9/8`) | `76/77/78` (`c13/17`) | **`55/56/57`** (`f1, c1/1`) |
| `p17b_e19_e100` | `33,261` | Replayed `scores.npz` | `86` | `0.987 / 0.992` | `0.906/0.886/0.848` | `13/22/19` (`c0/0`) | `36/39/47` (`c1/3`) | `75/75/73` (`c11/10`) | `29/33/38` (`f1, c0/1`) |

**Verdict on Pareto shift:** Phase 1.7b genuinely moved the **cut-rejection** frontier (`14 → 55` at `c≤1`, `19 → 66` at `c≤5`, `30 → 72` at `c≤10`), **but regressed the core recognition-vs-FA frontier** (`p17_base_e40` dominates at `FA=0`, `FA≤1` worst-case vs `clean`, and `FA≤10`). Note also `p17b_e19_e100` (identical config to `e15`, different seed `7319`) dropped to `36/39/47 @ FA≤1` (`W3_AUC 0.995→0.987`), demonstrating **high tail variance** from single-seed selection on a `103`-file dev set.

---

## C. Peer-Reviewed Literature Review & Metric Hygiene

> [!NOTE]
> **Critical Metric Distinction:** Nearly all famous GSC V2 papers (`96.6–98.7%`) report **12-class *isolated* 1-second clip accuracy** (`yes/no/up/down/left/right/on/off/stop/go` + `unknown` + `silence`). They are **NOT** directly comparable to continuous **streaming event recall at `≤ 1 FA/h` across 5 h of hard speech + `≤ 1/103` truncated-word rejection**.

| Paper / System | Method & Why It Works | Dataset / Protocol | Params / MACs | Reported Performance | Hardware / ASIC Fit & Relevance to SENTINEL |
|---|---|---|---|---|---|
| **DS-CNN** — Zhang et al., *Hello Edge* (arXiv:1711.07128, 2018) | Depthwise-separable 2D CNN + global avg pool; cuts FLOPs & params vs 2D CNN. | GSC v1, **12-class isolated** | S/M/L: `~38k / ~188k / ~497k` params; `~5.4M–56.9M` Ops *(MLPerf Tiny ref DS-CNN: `52.5 KB`, `~2.7M MACs`)* | `94.4%` (S) / `94.9%` (M) / `95.4%` (L) isolated | Baseline family SENTINEL already uses. Weakness: global avg pool drops phonetic order unless multi-tap/temporal preserved. |
| **TC-ResNet** — Choi et al., *Interspeech 2019* (arXiv:1904.03814) | 1D temporal conv treating frequency bands as channels; full-band receptive field per layer. | GSC v1, **12-class isolated**, 40 MFCC, 10 ms stride | `TC-ResNet14-1.5`: `305k` params, `6.7M` mults | `96.6%` isolated (`385×` faster than 2D CNN on Pixel 1) | Fast & streaming-friendly, **but** no frequency translation equivariance (worse under pitch shift/speaker variety than BC-ResNet). |
| **MatchboxNet** — Majumdar & Ginsburg, *Interspeech 2020* (arXiv:2004.08531) | 1D time-channel separable conv + residuals + background speech/noise classes. | GSC v1/v2, **isolated**, 64 MFCC, 25 ms/10 ms | `3×2×64`: `93k` params, `11.3M` mults | `97.5%` GSC v1; `≈97.6%` scaled GSC v2 | Confirms **explicit background-speech augmentation** + **10 ms hop** boost noisy robustness; `93k` INT8 pushes SRAM area. |
| **BC-ResNet** — Kim et al., *Interspeech 2021* (arXiv:2106.04140) | **Broadcasted residual learning**: 2D freq-depthwise + **SubSpectral Norm (SSN)**, avg over freq, 1D temporal conv, broadcast back to 2D! | GSC v1/v2, **12-class isolated**, 40 log-Mel, **30 ms/10 ms** | `BC-ResNet-1`: **`9.2k` params, `3.1M` mults**; `-3`: `54.2k`, `16.2M`; `-8`: `321k`, `89.1M` | **`96.9%` v2 (`9.2k`!)**, `98.7%` v2 (`321k`) | **Highest accuracy-per-parameter & per-MAC known.** SSN preserves sub-band formant cues (`/m/` vs `/ɑː/` vs `/n/`)! Causal-adapted BC-ResNet is our top architecture template. |
| **CTC / W-CTC / DONUT** — Myer & Tomar (*NeurIPS 2018*, arXiv:1811.10736); Kim et al. (*Interspeech 2025*, `kim25d`); NTC-KWS (2024) | Predicts ordered phoneme/blank sequence over time; streaming forward/forced-alignment checks *exact order* (`/m ɑː r v ɪ n/`). | Continuous / LibriPhrase hard-negatives | DONUT: `168k` GRU; small CTC-TCN possible | Robust to deletion/truncation & confusable pairs | **Direct solution to RC-6 (phonetic order)!** Full CTC decode adds runtime complexity, so **training-only phoneme-state auxiliary supervision** (0 deploy cost!) captures the ordering benefit without RNN/beam SRAM cost. |
| **Survey & TTA** — López-Espejo et al., *IEEE Access 2021* (arXiv:2111.10592); AdaKWS (arXiv:2505.14600); LLM-Synth4KWS (arXiv:2505.22995) | Catalogs streaming vs isolated gap, PCEN/log-Mel frontends, hard-negative confusable mining, two-stage hypothesizer+verifier. | Cross-benchmark | — | Confirms streaming FRR/FA@h requires event/sequence modeling + careful frontend | Directly motivates separating **recognition-first training** from **realistic endpointing/rejection** and hard-confusable mining (`seven/nine/one/learn/happy`). |
| **Vocell** — Giraldo et al., *JSSC 2020* (65 nm) | Mixed-signal SoC, integrated KWS + SV, HW-aware tuning & scheduling. | Speaker-specific TIMIT/TIDIGITS | — | `10.6 µW` avg / `18.3 µW` peak (`98.5%` KWS) | Classic reference; not directly comparable to speaker-agnostic 130 nm GSC V2. |
| **µKWS** — Shan et al., *JSSC 2021* (28 nm) | Serial-FFT MFCC, binarized DS-CNN, framewise incremental compute, near-Vt. | GSCD subset | `0.23 mm²` (28 nm) | `0.51 µW` @ `40 kHz`, `0.41 V` | Proves **framewise incremental** + **serial FFT** slash memory/power (same philosophy as SENTINEL's sparse cache!). |
| **AAD-KWS** — *JSSC 2022/2023* (28 nm) | Embedded acoustic activity detector clock-gating NN + tunable detection window. | 2-keyword GSCD | — | `0.36 µW` quiet / `0.8 µW` normal (`97.8%` 2-kw) | Validates SENTINEL's Direction A activity-gating thesis — **and** notes *tunable detection window* for variable keyword length! |
| **Skip-RNN SoC** (*JSSC 2023/2024*, 28 nm) & **Chameleon** (arXiv:2505.24852, 40 nm) | Adaptive frame skipping (`76%` skip); multiplier-free TCN PE array (`3.1 µW`, `93.3%` 12-class GSC). | GSC 7-class / 12-class | — | `1.48 µW` / `3.1 µW` | Shows **multiplier-free gating + compact TCN + latch/compact SRAM** scale cleanly — though `130 nm` SG13G2 has higher leakage and SRAM macro area than `28/40 nm`. |
| **HANNAH** (arXiv:2209.03807, 22FDX) | HW/NN co-design analytical models. | KWS / VAD / WWD | — | **SRAM = ~90% of total cell area** | Matches our SG13G2 estimate identically: **SRAM macros dominate area**, so quantization & packed banking matter more than shaving 5k MACs. |

---

## D. Acoustic & Fragment Benchmark Investigation

> [!NOTE]
> **Raw WAV Availability Disclosure:** Raw Speech Commands V2 `.wav` files are **not** stored on this VM disk (they reside on Kaggle `sylkaladin/speech-commands-v2`). All plots and statistics below use verified `meta.json` annotations (`bounds()`, `remaining`, `cut_samples`, `removed_rms`, `sir`, `censored`), saved `front` buffers, and tick-by-tick `scores.npz` trajectories. **Visual waveform + Mel-spectrogram inspection of the 7 flagged recordings (`02e42bed`, `2c727642`, `5b32733e`, `8a90cf67`, `b0c0197e`, `bdb26021`, `happy/f34e6f44`) is mandatory as Step 0** once Kaggle/dataset access is attached.

![SENTINEL Phase 1.8 Forensic Diagnostics](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/49d73768-aa4a-4177-95a6-3800387c7db1/p18_forensics.png)

### 1. Worst Clean Targets (`p17_base_e40` vs `e15`, `e18`, `206k` teacher)
- **Bounds/click anomalies (`dur < 200 ms`):** `marvin/02e42bed_nohash_0.wav` (`80 ms`, `pair`, `-0.04`), `marvin/2c727642_nohash_1.wav` (`150 ms`, `interrupt`, `+1.71`).
- **Fast speakers (`230–340 ms`, `8` files):** `07de53d3` (`260 ms`, `-1.81`), `c0e3ff37` (`340 ms`, `-2.58`), `3de53d23` (`340 ms`, `-0.87`), `24cab2cb` (`340 ms`, `+0.36`), `7464b22e` (`340 ms`, `+0.45`), `85c60942` (`230 ms`, `-0.24`), `fa52ddf6` (`340 ms`, `+2.62`).
- **Exceeds `768 ms` RF (`12` files):** `5b32733e` (`980 ms`, `-4.22` clean / **`-8.99` +10 dB**), `8a90cf67` (`990 ms`, `-1.59`, peaks at **`-80 ms`**), `55feffd5_1` (`1000 ms`, `-0.25`), `4d463b96` (`990 ms`, `-0.21`), `fde2dee7` (`890 ms`, `+0.08`), `6a27a9bf` (`850 ms`, `overlap SIR -2.27 dB`, `+1.51`).
- **Negative-SIR `clean` overlaps (`4` files):** `8335f893` (`-14.09 dB`), `1e02ffc5` (`-4.82 dB`), `6a27a9bf` (`-2.27 dB`), `3aa6f4e2` (`-2.03 dB`).
- **Repeated failing speaker:** `55feffd5` accounts for `2/2` clips in the worst 25.

### 2. Complete `p14` Fragment Probe Taxonomy (`103` unique dev sources)
Distributions: `rem_ms = [0, 192, 272, 356, 473, 694, 893]`, `cut_ms = [100, 109, 129, 173, 215, 231, 248]`, `tot_ms = [100, 372, 450, 530, 670, 886, 1000]`, `rm_rms = [0.0054, 0.0138, 0.0241, 0.0529, 0.0933, 0.1410, 0.3159]`, `rem/tot = [0.00, 0.46, 0.59, 0.69, 0.77, 0.83, 0.89]`.

| Category | `n` | `e40 @ 3.375` (`ab/co`) | `e18 @ 2.5` (`ab/co`) | `e18 @ 4.75` (`ab/co`) | `e15 @ 3.25` (`ab/co`) |
|---|---:|---|---|---|---|
| Empty prefix (`rem == 0`, `02e42bed`) | `1` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| Short prefix (`0 < rem < 200 ms`) | `11` | `0 / 1` | `0 / 1` | `0 / 0` | `0 / 0` |
| Mid prefix (`200 ≤ rem < 400 ms`) | `50` | `0 / 12` | `0 / 2` | `0 / 0` | `0 / 1` |
| **Long prefix (`rem ≥ 400 ms`)** | **`41`** | **`11 / 13`** | **`9 / 5`** | **`1 / 1`** | **`6 / 5`** |
| **Faint tail (`rm_rms < 0.012`, below noise bed)** | **`8`** | **`4 / 4`** | **`4 / 2`** | **`1 / 0`** | **`3 / 3`** |
| Very faint tail (`rm_rms < 0.008`, `bdb26021`, `e8c3c5ca`) | `2` | `2 / 2` | `2 / 1` | `1 / 0` | `1 / 2` |
| Strong tail (`rm_rms ≥ 0.020`) | `89` | `5 / 20` | `4 / 6` | `0 / 1` | `3 / 3` |
| Nearly complete (`rem/tot ≥ 0.75`) | `30` | `9 / 10` | `6 / 4` | `0 / 1` | `5 / 3` |
| **Nearly complete & long (`rem≥400 & r/tot≥0.75`)** | **`28`** | **`9 / 10`** | **`6 / 4`** | **`0 / 1`** | **`5 / 3`** |
| Short cut (`cut_ms < 150 ms`) | `42` | `9 / 11` | `5 / 4` | `0 / 1` | `4 / 3` |

**Key finding:** **100% (`9/9`) of `e18@2.5` aborted-cut triggers** and **100% (`11/11`) of `e40@3.375` aborted-cut triggers** occur at `rem_ms ≥ 400 ms`! And **`bdb26021`** (`rem=679 ms, cut=231 ms, rm_rms=0.0054` — *less than half the `0.012` noise bed!*) is literally the #1 hardest aborted trigger even at `e18@4.75`.

**Proposed supplementary benchmark (for approval; frozen `p14` stays untouched and reported first):**
Keep all 103 sources in the frozen `p14` report, and *additionally* report:
1. **Unambiguous incomplete tier**: `rem > 0`, `cut_ms ≥ 150 ms`, `rm_rms ≥ 0.020` (audible removed syllable/coda), `rem/tot < 0.75`.
2. **Hard faint-tail / nearly-complete tier**: `rm_rms < 0.012` OR `rem/tot ≥ 0.75` OR `cut_ms < 150 ms`.
3. **Human listening check (Step 0)**: verify whether `b0c0197e`, `4abefdf5`, `541120c7`, `bdb26021`, `e8c3c5ca` actually still sound like complete *"MARVIN"*.
4. **Anomaly flags**: separately tag `dur < 200 ms` (`02e42bed`, `2c727642`) and `overlap SIR < 0 dB` (`4` files) in diagnostic tables without dropping them from frozen denominators.

---

## E. Architecture Decision Document

| Candidate | Concept | Verdict | Rationale |
|---|---|---|---|
| **A. Improved Compact Acoustic Classifier** | Causal DS-CNN/TCN with fixed log₂-Mel floor (`1e-6`), `~1,024 ms` RF, multi-tap ordered head | **Selected foundation** | Directly fixes RC-1 (dynamic range) + RC-4 (RF truncation) + RC-6 (temporal order) within `3` packed INT8 SRAM banks. |
| **B. Phoneme-Aware Temporal Recognition** | **Broadcasted Residual (BC-ResNet-style) + SubSpectral Norm (SSN)** + **training-only** phoneme-state auxiliary head (`/m/-/ɑː/-/r/-/v/-/ɪ/-/n/` order) + zero deploy cost | **Selected upgrade (combine A + B)** | Preserves sub-band formant cues (`/m/` vs `/v/` vs `/n/`), fixes `happy/follow/dog/seven/nine` confusion, **0 extra deployed SRAM or MACs** for the phoneme head! |
| **C. Two-Stage Wake + Conditional Verifier** | Cheap stage-1 hypothesizer (`~10–15k`) + stage-2 verifier (`~10–15k`) invoked only on candidate ticks (`z ≥ z_cand`) | **Deferred (Phase 1.9 fallback)** | Strong idea once stage-1 hits `≥95%` recall at `≤5–10 FA/h`, **without** the old 1.6 veto-release bug. Not needed yet until we fix RC-1/RC-2/RC-4/RC-6 first. |
| **D. Improved Acoustic Frontend** | **(D1) Fix `Front` floor/norm** (`1e-12 → 1e-6` or active-speech `mean/std` + **SSN**) at **0 hardware cost**; **(D2) Test `10 ms` hop / `40`-band Mel** | **D1 Mandatory now; D2 Optional Phase 1.8b** | Fixing the `1e-12` clamp costs **zero** gates/SRAM/cycles and removes the `1.73σ` digital-zero cliff. Moving to `10 ms` hop increases FFT work by `1.6×`, so test D1 first on the exact `16 ms` frontend to stay cycle-safe (`<1.28M`). |

**Selected Primary Architecture (`SENTINEL-P18-BC`):**
- **Frontend (D1, 0 extra ASIC cost):** Same `512`-sample Hann, `256`-sample (`16 ms`) hop, `32` Mel bands, **fixed floor `clamp_min(1e-6)` (`-19.93` bits, `-60 dBFS`)** and **`mean`/`std` fitted on active speech + ambient beds (excluding digital-zero padding)** — restoring speech dynamic range from `<0.9σ` to `~3–4σ`!
- **Backbone (A + B):** Causal **BC-ResNet-style** 5-stage block stack (`channels ≈ [8, 16, 32, 48, 64]`, **~18–24k deployed params** — *smaller* than `p17`'s `31.5k`!), keeping **frequency sub-bands with SSN (4 sub-bands)** and causal temporal dilations **`(1, 1, 2, 4, 8)`** giving **`RF ≈ 64 frames = 1,024 ms`** (covers `100%` of Speech Commands V2 1-second utterances!).
- **Ordered Temporal Readout (0 extra RNN state):** Concatenate `4` ordered frame taps `[t-24, t-16, t-8, t]` (spanning `384 ms` ending at `t` — catches `/mɑːr/`, `/vɪ/`, `/n/`, and post-word release!) into a compact linear/bottleneck wake head.
- **Training-Only Supervision (0 deployed cost):**
  - Clean 35-class word CE head (restored clean, **no `CUT_CLASS=35` pollution**!).
  - **Phoneme-phase auxiliary head** (optional 4-way or 6-way framewise target over `/m ɑː r | v ɪ | n | other/` approximated linearly across `[onset, end]` during Stage 1, or CMUdict-aligned later) so the backbone explicitly encodes phonetic *ordering* rather than duration/silence.
- **Gating:** Preserve **`G4b_fixed`** untouched (measured duty: `silence 0.00%`, `W0 0.04%`, `W1 9.68%`, `W2 20.13%`, `W3 57.44%`, `clean 28.17%`, `FFT -59.5%` clean / `-85.0%` W1 / `-74.8%` W2 / `-16.3%` W3).

---

## F. Complete Implementation Plan (Zero Repo Edits Until Approved)

Preserve `sentinel/p17/`, `sentinel/p17b/`, `G4b_fixed`, `p14/fragments.py`, `main`, and PR #3 untouched. Create isolated branch `exp/p18-recog-first` with:

1. **`sentinel/p18/front.py`**: `FrontV2` (exact `512/256/32` Mel bank, `clamp_min(1e-6)`, active-speech/ambient `mean`/`std` fit, optional `pcen` toggle for ablation, bit-exact streaming check).
2. **`sentinel/p18/arch.py`**: `BCWake` (causal BC-ResNet blocks, 4-group SSN, `RF = 64 frames / 1,024 ms`, multi-tap ordered readout) + `CacheP18` (exact sparse absolute-frame cache with `<1e-5` FP32 dense parity check) + `estimate_p18` (cycle & SRAM bank estimator).
3. **`sentinel/p18/scenes.py`**: Fix RC-3 & RC-5 **in training only** — keep continuous noise bed across `end` (no digital-zero fade cliff!), include censored/long (`≥800 ms`) and short (`250–350 ms`) `MARVIN`s + realistic `overlap` (`SIR ∈ [-5, +15]` dB) in Stage 1, hard-negative confusable oversampling (`nine`, `seven`, `one`, `learn`, `down`, `follow`, `forward`, `happy`) in Stage 2.
4. **`sentinel/p18/loss.py`**: **Staged curriculum** separating recognition from rejection:
   - **Stage 1 (Recognition First — epochs 1–60):** Pure complete-word detection (`pos=1.0`, `comp=1.0`, `comp_hard=0.5`, `amb=0.25`, `aux_35=0.5` clean-only, **`cut_weight = 0.0`, `pair_rank = 0.0`**!).
   - **Stage 2 (Timing & Realistic Rejection — epochs 61–100):** Gradually introduce **only unambiguous** (`cut_ms ≥ 150 ms`, `rm_rms ≥ 0.020`, `rem/tot < 0.75`) cut pairs (`cut_weight` ramp `0 → 0.5`, `pair_rank = 0.25`), **hard-stopped/rolled back** if `clean @ FA≤1` drops by `> 2` hits!
   - **Stage 3 (Calibration & Evaluation — zero training):** Full frozen `p17` + `p14` dev evaluation + supplementary tiered fragment report.
5. **`sentinel/p18/evaluate.py`**: Evaluate **BOTH** deployed `wake` head (`isolated_wake`, `clean/+20/+10`, `FA`, `cuts`) **AND** `aux` head separately; full Pareto curves, timing, `G4b_fixed` penalty & savings.
6. **`tests/p18/`**: Regression tests verifying: (a) `FrontV2` dynamic range & causal parity, (b) `CacheP18` vs dense `<1e-5`, (c) zero dev/cal/test leakage, (d) zero digital-zero step-edge artifacts, (e) Stage-1→Stage-2 rollback guard, (f) exact cycle/MAC hooks.
7. **`configs/p18_primary.yaml`** + **`scripts/kaggle18/`**: Clean reproducible Kaggle packager parameterized with `--owner <new_username>`.

---

## G. Hardware Feasibility Report (IHP SG13G2 `130 nm`)

Reference macro from [COST.md](file:///home/antigravity/DakshLohchab/sentinel-asic/docs/phase1_7/COST.md): `RM_IHPSG13_1P_8192x32_c4.lef` = `1,520.16 × 618.30 µm` = **`0.940 mm²` per `32 KiB` bank**. Target die = **`5.0 mm²`** total.

| Configuration | Logical Memory | `32 KiB` Banks (Padded) | SRAM Macro Area Only | Remaining for Logic + Pads | Status vs. `5 mm²` |
|---|---:|---|---:|---:|---|
| Baseline `Wake` (`31.5k`, FP32, unpacked) | `248.9 KiB` | `13` (`416 KiB`) | `12.22 mm²` | — | **Infeasible (FP32)** |
| `exp15` / `exp18` (`33–36k`, FP32, unpacked) | `255–267 KiB` | `14` (`448 KiB`) | `13.16 mm²` | — | **Infeasible (FP32)** |
| `p17/exp15` *(est. INT8 w/a + PCM16, unpacked)* | `90.6 KiB` | `9` (`288 KiB`) | `8.46 mm²` | — | **Still infeasible** |
| `p17/exp15` *(est. INT8 w/a + PCM16, packed)* | `90.6 KiB` | **`3` (`96 KiB`)** | **`2.82 mm²`** | `~2.18 mm²` | Feasible estimate* |
| **`SENTINEL-P18-BC`** *(est. `20k` INT8, 1 s RF, packed)* | **`74.6 KiB`** | **`3` (`96 KiB`)** | **`2.82 mm²`** | `~2.18 mm²` | **Feasible estimate*** |
| `SENTINEL-P18-BC` *(est. reduced PCM ring)* | `58.7 KiB` | `2` (`64 KiB`) | `1.88 mm²` | `~3.12 mm²` | Best margin* |
| Future 2-stage (`15k+10k` INT8, packed) | `81.7 KiB` | `3` (`96 KiB`) | `2.82 mm²` | `~2.18 mm²` | Feasible estimate* |

*\*Analytical estimates only — **NOT** INT8/PTQ/QAT verification, synthesis, P&R, or silicon power claims. Actual IHP SG13G2 standard-cell logic, FFT/MAC array, padframe, routing overhead, SRAM bandwidth/port conflicts, and physical leakage/dynamic power must be verified in a later authorized hardware phase. On-chip `PCM16` ring + single-port time-multiplexed SRAM (`3 × 32 KiB`) leaves `~2.18 mm²` for logic + pads.*

**Measured `G4b_fixed` Schedule Savings (preserved across `clean/+20/+10/W0..W3`, `exp18_100` report):**
- `silence`: `0.00%` duty (`-100%` FFTs) | `W0`: `0.04%` (`-100%`) | `W1`: `9.68%` (`-85.0%` FFTs) | `W2`: `20.13%` (`-74.8%` FFTs) | `W3`: `57.44%` (`-16.3%` FFTs) | `clean/+20/+10`: `28–31%` duty (`-57% to -60%` FFTs).
- Cold deadline: `128 ms` (`1,280,000` cycles @ `10 MHz`); `0` drops, `0` late arrivals verified for `Wake` (`1.25M`), `exp15` (`1.21M`), `exp18` (`1.24M`). `SENTINEL-P18-BC` targets **`< 1.15M` cold cycles** with `~20k` params and the existing `16 ms` hop. *(Do NOT claim physical power reduction from MAC/FFT counts alone.)*

---

## H. Bounded GPU Execution Plan (Requires Approval First)

**NOT a 20-experiment sweep.** One tightly bounded, reproducible Kaggle T4 GPU run (**~2.0–3.5 GPU hours total**) with explicit go/no-go gates:

1. **Step 0 — Data & Acoustic Verification (~10 min, CPU/Kaggle, 0 training):**
   - Generate and inspect real waveforms + Mel spectrograms (comparing `1e-12` vs `1e-6` clamp!) for `02e42bed`, `2c727642`, `5b32733e`, `8a90cf67`, `b0c0197e`, `bdb26021`, `happy/f34e6f44`.
   - Verify exact V2 SHA-256 digests, `FrontV2` stats, `CacheP18` parity (`<1e-5`), and `estimate_p18` (`<1.28M` cold cycles).
2. **Step 1 — Stage 1 Recognition-First Fit (~1.0–1.5 h T4, 1 seed + optional confirm seed only if promising):**
   - Train `SENTINEL-P18-BC` with **zero cut penalty** (`cut=0, pair_rank=0`), fixed `FrontV2 (1e-6)`, `RF = 1,024 ms`, continuous noise beds, realistic duration/overlap coverage, and clean 35-class auxiliary CE.
   - **Go/No-Go Gate #1:** Must meaningfully beat `p17_base_e40` (`79/77/69` @ `FA≤1`, `iso=96`, **`wake_iso`** measured directly) toward **≥ 90–95/103 @ `FA≤1`**! If Stage 1 does **not** beat `85/103` worst-case @ `FA≤1`, **STOP** and test Frontend D2 (`10 ms` hop / `40`-Mel) or inspect Step 0 WAV errors — do **NOT** enter Stage 2!
3. **Step 2 — Stage 2 Gentle Rejection Fine-Tune (~0.5–1.0 h T4, only if Gate #1 passes):**
   - Resume from best Stage-1 checkpoint with mild unambiguous-cut loss (`cut_ms ≥ 150`, `rm_rms ≥ 0.020`, `rem/tot < 0.75`), strict rollback if `FA≤1` recall drops `>2` hits.
   - Report **both** frozen `p14` (`≤1/103`) **and** supplementary tiered fragment metrics, plus `continuous` vs `G4b_fixed` penalty, timing, and full Pareto curves.
4. **Stop Condition:** Stop immediately after Step 1 (if Gate #1 fails) or Step 2 (report results + request approval for confirmation/seed replication or INT8). **Independent confirmation stays closed.**

**Remaining Uncertainties:**
1. Exact perceptual contents of `02e42bed` (`80 ms`), `5b32733e` (`980 ms`), `bdb26021` (`rm_rms=0.0054`) until Step 0 WAVs are inspected.
2. Whether `16 ms` hop suffices for `<350 ms` fast `MARVIN`s once `FrontV2` (`1e-6` clamp) + `RF=1,024 ms` + Stage-1 training are applied (versus needing `10 ms` hop in D2).
3. Whether **frozen** `p14` (`≤1/103` cuts including `bdb26021` `rm_rms=0.0054` & `b0c0197e` `r/tot=0.83`) can ever co-exist with `≥98/103` recall even for a `95%+`-accurate detector.
4. Actual IHP SG13G2 physical area/power of `3 × 32 KiB` macros + logic + padframe.

---

## I. Progress Log & Approval Request

- **Preserved intact:** `main`, `b051a1b`, `a290684`, PR #3 ([pull/3](https://github.com/DakshLohchab/sentinel-asic/pull/3)), `exp/p17b-kaggle` (`beba13d`), all 20 private Kaggle outputs under `/home/antigravity/sentinel17_baseline/`, and [phase1_7b_report.md](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/49d73768-aa4a-4177-95a6-3800387c7db1/phase1_7b_report.md).
- **Kaggle account note:** You requested switching to a new Kaggle API token (`KAGGLE_API_TOKEN`) because `regqfc` has `10.1 min` remaining until Dec 26 UTC. Save the new token via the credential card sent in the previous turn when ready; we will clear `access_token_cache.json`, verify quota, and pass the new `--owner`.
- **No GPU training started.** **Ready for your approval on:**
  1. Implementing `sentinel/p18/` (clean isolated branch `exp/p18-recog-first`) + CPU unit tests & parity verification.
  2. Running **Step 0** (WAV spectrogram audit) + **Stage 1** recognition-first Kaggle T4 run (`~1.0–1.5 h`) with **Gate #1** before Stage 2.
  3. Whether to add the **supplementary tiered fragment report** alongside the unchanged frozen `p14` benchmark (and separately note the `02e42bed (80 ms)` / `SIR < 0 dB` anomalies).
