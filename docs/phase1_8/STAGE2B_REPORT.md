# SENTINEL — Phase 1.8 Stage 2b Report & Roadmap to `≥95%` + `≤1/103` Cuts

**Stage 2b run:** `dakshlohchab886/sentinel-18-stage2b` (`COMPLETE`, **`20.55 min`** / `1,232.7 s`, commit `da72677`)  
**Quota remaining (`dakshlohchab886`):** **`28.70 h / 30.00 h`** (`77.72 min` total across Stage 1 + 2a + 2b)  
**Model:** `BCWake C56_h24` (`28,881` deployed params, `RF=63` / `1,008 ms`, frozen `FrontV2` `1e-6`, `G4b_fixed` unchanged)  
**Local archives:** `/home/antigravity/sentinel17_baseline/p18_stage2b_out/SENTINEL18_S2/p18_stage2b_bcresnet_speechcut_spike/`

---

## 1. Full Controlled Comparison (`FA/h ≤ 1`, `n=103`, Identical Frozen `p14` Rules)

| Model | Cutoff (`FA≤1`) | Cont Hits (`c/20/10/0/-5`) | `G4b_fixed` (`c/20/10/0/-5`) | `p14` Cuts (`ab/co`) | `UI` (`/46`, `ab/co`) | `FAINT` (`/8`) | `NEAR≥75%` (`/30`) | `iso` (`aux` / `w≥0`) | `cuts≤1` (`c/20/10`) |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `p17_base_e40` | `3.375` | `79 / 77 / 69 / 45 / 12` | `79 / 77 / 69 / 41 / 3` | `11 / 26` | `0 / 11` | — | — | `96` / `n/a` | `38 / 25 / 14` |
| `p17b_exp18_e100` | `2.500` | `71 / 71 / 70 / 62 / 39` | `71 / 71 / 70 / 57 / 5` | `9 / 8` | `1 / 2` | — | — | `87` / `n/a` | **`55 / 56 / 57`** |
| **`p18_s1_e40`** *(recog only)* | `2.125` | **`89 / 88 / 87 / 76 / 46`** | **`89 / 88 / 87 / 69 / 6`** | `85 / 84` | `38 / 40` | `7 / 7` | `25 / 25` | `100` / **`96`** | `6 / 6 / 2` |
| `p18_s2a_e20` | `2.375` | `75 / 77 / 75 / 65 / 30` | `75 / 77 / 75 / 59 / 4` | `14 / 40` | `1 / 16` | `4 / 6` | `10 / 17` | **`102`** / `93` | `47 / 38 / 27` |
| `p18_s2a_e30` | `2.000` | `78 / 79 / 79 / 71 / 50` | `78 / 79 / 79 / 65 / 7` | `21 / 46` | `4 / 18` | `5 / 6` | `13 / 19` | `100` / `91` | `25 / 20 / 8` |
| `p18_s2a_e40` | `3.000` | `73 / 76 / 74 / 63 / 35` | `73 / 76 / 74 / 58 / 6` | `12 / 30` | **`0 / 11`** | `4 / 6` | `9 / 13` | `101` / `92` | `36 / 29 / 16` |
| `p18_s2b_e10` | `1.500` | `78 / 79 / 79 / 71 / 40` | `78 / 79 / 79 / 65 / 5` | `27 / 40` | `5 / 14` | `5 / 6` | `16 / 19` | **`102`** / `91` | `40 / 36 / 20` |
| **`p18_s2b_e20`** | `1.500` | `78 / 81 / 79 / 69 / 45` | `78 / 81 / 79 / 63 / 5` | `25 / 45` | `4 / 15` | `5 / 6` | `16 / 20` | **`102`** / `91` | `31 / 23 / 10` |
| **`p18_s2b_e30`** | `2.875` | `73 / 76 / 75 / 62 / 18` | `73 / 76 / 75 / 58 / 2` | **`12 / 27`** | **`1 / 8`** | `4 / 6` | **`8 / 13`** | `100` / `93` | `16 / 17 / 4` |
| **`p18_s2b_e40`** ★ | **`1.750`** | **`80 / 81 / 78 / 69 / 45`** | **`80 / 81 / 78 / 63 / 7`** | `26 / 42` | `6 / 14` | `5 / 6` | `15 / 20` | `101` / `92` | `21 / 13 / 3` |
| `p18_s2b_e50` | `2.000` | `77 / 78 / 76 / 69 / 37` | `77 / 78 / 76 / 63 / 6` | `19 / 33` | `3 / 11` | `5 / 6` | `12 / 16` | `101` / `91` | `29 / 23 / 7` |

### Key Stage 2b Verification
- **Run health:** `cut_share_frac = 0.261–0.287` (no cut domination!), `GPU parity = 3.3e-6`, `peak VRAM = 99.88 MB`, `ckpt round-trip = 0.0`, `FrontV2` frozen, `W3_AUC10 = 0.999`, `0.00 pp` `G4b_fixed` loss on all primary conditions.
- **What Stage 2b improved over Stage 2a:**
  - `FA≤1` best hits jumped **`78/79/79 → 80/81/78`** (`+1/+4/+9` vs `p17_base_e40`, **`+9/+10/+8` vs `exp18`**!) at a tighter cutoff **`c=1.750`** (down from `3.000`).
  - `continued` `p14` cuts improved **`30 → 27`** (`s2b_e30`), **`UI continued`** dropped **`11/46 → 8/46`** (`1/46` aborted!), and `FA=0` improved **`70/66/66 → 73/76/75`** (`s2b_e30`, `cuts=12/27`).
  - `W3` #1 spike stayed crushed (`≤2.95` vs `4.39` in Stage 1 `e60`; #2 spike `≤1.29`!).
  - **`LONG (≥800 ms)`** reached **`8/7/7` (`61%`)** (vs `4/4/2` in `exp18` and `6/5/4` in `p17_base_e40`).
- **What did NOT recover:** `SHORT (<350 ms)` stayed at **`1–2 / 10`** (even with `short_pos_boost=1.6`) because `100–250 ms` cuts overlap complete `230–340 ms` `MARVIN`s at `BCWake`'s `128 ms`-spaced readout taps.
- **Recall ceiling check (ignoring cuts):**

| Model | `raw_pk ≥ 0.0` (`c/20/10`) | `FA≤1` | `FA≤10` | `FA≤50` | `FA≤100` |
|---|---|---|---|---|---|
| **`p18_s1_e40`** | **`94 / 95 / 94`** (`91.6%`) | **`89 / 88 / 87`** | **`90 / 91 / 91`** | **`96 / 94 / 97`** | **`95 / 96 / 97`** |
| `p18_s2a_e40` | — | `73 / 76 / 74` | `91 / 88 / 84` | `95 / 91 / 91` | `95 / 91 / 91` |
| `p18_s2b_e40` | `91 / 90 / 90` | `80 / 81 / 78` | `87 / 86 / 85` | `93 / 93 / 89` | `93 / 93 / 89` |
| `p17b_exp18` | — | `71 / 71 / 70` | `76 / 77 / 78` | `86 / 84 / 85` | `85 / 85 / 86` |

![Stage 2b Dev Comparison](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/49d73768-aa4a-4177-95a6-3800387c7db1/p18_s2b_eval/p18_stage1_compare.png)

---

## 2. Smoking-Gun Forensics: Top 10 Cut Leaks in `s2b_e30`

**10 out of 10 (`100%`) top `ABORTED` leaks and 9 out of 10 (`90%`) top `CONTINUED` leaks are NOT `unambiguous_incomplete`!**

| Group | Clip | Tier | `cut` / `r/t` / `rm_rms` | `S1_e40` | `S2b_e30` | `exp18` |
|---|---|---|---|---:|---:|---:|
| Aborted | `e8c3c5ca_nohash_0` | **`FAINT`** | `196 ms` / `0.71` / **`0.0067`** | `6.56` | `6.85` | `5.11` |
| Aborted | `fde2dee7_nohash_1` | **`NEAR≥75%`** | `129 ms` / `0.87` / `0.0213` | `5.59` | `5.26` | `3.86` |
| Aborted | `826268f8_nohash_0` | **`FAINT`** | `108 ms` / `0.89` / **`0.0119`** | `5.65` | `5.08` | `3.25` |
| Aborted | `bdb26021_nohash_0` | **`FAINT`** | `231 ms` / `0.75` / **`0.0054`** | `5.77` | `4.99` | `4.61` |
| Aborted | `6a27a9bf_nohash_0` | **`NEAR≥75%`** | `153 ms` / `0.82` / `0.0227` | `4.72` | `4.84` | `3.45` |
| Aborted | `4abefdf5_nohash_0` | **`FAINT`** | `137 ms` / `0.82` / **`0.0116`** | `5.55` | `4.78` | `4.63` |
| Aborted | `16db1582_nohash_0` | `NEAR≥75%` | `108 ms` / `0.79` / `0.0258` | `6.38` | `4.12` | **`-0.31`** |
| Aborted | `0e17f595_nohash_0` | `SHORT<150` | `145 ms` / `0.71` / `0.0837` | `7.02` | `3.83` | **`-2.80`** |
| Continued | `bdb26021_nohash_0` | **`FAINT`** | `231 ms` / `0.75` / **`0.0054`** | `6.36` | `7.05` | `3.60` |
| Continued | `b0c0197e_nohash_0` | **`NEAR≥75%`** | `119 ms` / `0.83` / `0.0232` | `6.84` | `7.03` | `5.79` |
| Continued | `e8c3c5ca_nohash_0` | **`FAINT`** | `196 ms` / `0.71` / **`0.0067`** | `5.75` | `6.99` | `2.01` |
| Continued | `ff2b842e_nohash_0` | **`UI`** *(only real leak in top 10!)* | `178 ms` / `0.53` / `0.1010` | `4.85` | `4.84` | **`1.23`** |

> [!WARNING]
> **Two separate causes explain why `s2b` fell short of `exp18` on `cuts ≤ 1` (`29/23/7` vs `55/56/57`):**
> 1. **`cut_min_removed_rms=0.015`** intentionally skipped faint tails during training, so `s2b` never learned to suppress the `4–6` `FAINT` clips (even though frozen `p14` still counts all `8` of them against `≤1/103`).
> 2. **`BCWake`'s `stem_t_stride=2` (`32 ms`) + `128 ms`-spaced readout taps `(12, 8, 4, 0)`** are **8× coarser** than `exp18`'s `16 ms` `5-tap` readout — a `103–145 ms` trailing cut falls *between two adjacent taps* (compare `16db1582`, `0e17f595`, `ff2b842e`!).

---

## 3. Concrete Suggestions to Reach `≥95%` (`98/103`) AND `≤1/103` Aborted/Continued Cuts

### A. First: Be Scientifically Honest About the Real Ceilings
1. **Recall ceiling (`98/103` = `95.1%`):** On the unchanged `103`-file `dev` set, `3–5` targets are severely degraded (`8335f893` `SIR=-14.1 dB`, `6a27a9bf` `SIR=-2.3 dB`, `02e42bed` `80 ms` dead-zero source defect, `5b32733e` `10.1 dB` DC/hum, `64e48f55` `+0.4 dB` censored). Even at `FA≤50`, Stage 1 tops out at **`96/94/97`**. Reaching **`≥98/103` @ `FA≤1`** requires solving **every single non-impossible clip** plus lifting negative-SIR / quiet speech robustness.
2. **Frozen `p14` cut ceiling (`≤1/103`):** `bdb26021` (`rm=0.0054`), `e8c3c5ca` (`rm=0.0067`), and `b0c0197e` (`119 ms` post-word puff) still contain perceptually complete `MARVIN`s after cutting. **Even `exp18` (which dropped recall to `71/71/70`) triggers on all three at `FA≤1`!** Reaching `≤1/103` on frozen `p14` **strictly requires** either (a) exploiting non-semantic end-position/duration cues that destroy real recall, OR (b) pairing the strong recognizer with a realistic perceptual/endpoint verifier and reporting **both** frozen `p14` and tiered `unambiguous_incomplete` (`0/46` already achieved on `s2a_e40`!).

### B. Ranked Technical Actions (Highest Expected Gain per GPU Hour)

1. **Decoupled Conditional Endpoint Verifier (Candidate C — Highest ROI, Zero Deadlock!)**
   - **Why:** A single logit cannot simultaneously accept a quiet/short/overlapped `MARVIN` (`+1.5`) **and** reject a loud `MARVIN` missing `120 ms` (`+4.8`). Our Stage 1 **`wake` detector** already hits **`96/94/97`** (`102/103` isolated) and **`G4b_fixed`** already suppresses `85–100%` of `silence/W0/W1` FFTs!
   - **How:** Keep **Stage 1 `BCWake C56_h24`** frozen as the primary wake detector (with `wake ≥ 1.0` firing on **`<0.5%`** of frames!). Only on those rare candidate ticks, invoke a **tiny `1.5k–2.5k`-param fine-resolution (`16 ms` hop!) endpoint verifier** inspecting the **last `256 ms`** (`16` raw Mel frames + `16 ms` energy/nasal-coda envelope) trained specifically on `(full vs 100–250 ms cut)` in `silence`, `noise`, and `speech` contexts (including `100–145 ms` cuts!).
   - **Hardware cost:** Zero extra SRAM bank (fits in `M2`'s **`18.7 KB` free**!), `<0.1 ms` amortized compute, **no deadlock** (single-pass conditional), keeps `wake` at **`89–95+/103`** while sharply rejecting real incomplete words!

2. **Fine-Timing Readout Inside `BCWake` (`BCWake-EP`, Single-Factor Check Before Adding Verifier)**
   - Add a tiny causal **`k_time=3, dilation=1` (`32 ms` resolution!) depthwise temporal conv** right after `proj` (only **`168` extra params, `672` cold MACs = `0.03 ms`**, `Opt2a`-compliant!).
   - Gives the wake head sharp `32/64/96 ms` trailing `/n/`-coda timing instead of `128 ms` jumps — directly attacking the `103–145 ms` blind spot (`16db1582`, `0e17f595`, `ff2b842e`) while keeping `RF=63` (`1,008 ms`) and `102/103` representation.

3. **Push Stage 1 Recognition from `89/88/87` → `94–97/103` @ `FA≤1` (Attacking the Actual Misses)**
   - **Hard-negative mining on real `W3`-style confusables** (`no`, `seven`, `five`, `nine`, `learn`, `bird`, `go`, `house`, `right`) + our proven **`spike_threshold=0.0` damping** inside **Stage 1** (NOT waiting for Stage 2!): pulling `FA≤1` cutoff from `2.125 → 0.5–1.0` instantly recovers **`+4 to +7` already-positive hits (`89/88/87 → 94/94/93`!)**.
   - **Overlap SIR augmentation down to `-6 dB`** + **mild DC/low-freq drift augmentation** (directly targets `#14 5b32733e`, `#77 64e48f55`, `#101 c6ee87a7`!).
   - **Mild speed perturbation (`0.9×–1.1×`)** inside `train` (expands fast `<350 ms` and slow `≥800 ms` speaker coverage without altering `FrontV2`!).
   - **Multi-seed check (2–3 seeds, ~30 min each!) + Checkpoint/EMA SWA** (we have **`28.70 h`** left on `dakshlohchab886`!).

4. **Training Cut Distribution Decision (Transparent Trade-Off)**
   - Keep `cut_min_removed_rms=0.015` when optimizing for **real acoustic incompleteness** (gives `0/46` aborted UI without hurting real recall as badly).
   - Only remove the `0.015` floor if you explicitly want the model to chase **frozen `p14`'s `8` faint-tail artifacts** — knowing that doing so teaches click/duration shortcuts rather than phoneme completion.

5. **Lock Hardware & Quantization (`Opt2a` + `UINT8` Post-ReLU)**
   - `Opt2a` (`2-MAC/cyc @ 10 MHz`, `1D s-cache`): **`78,985 B`** (**`+19.3 KB` slack** in `3×32 KiB = 2.82 mm²`), **`115.06 ms` fused / `119.75 ms` conservative** cold, **`17.33 / 18.00 ms`** warm, **`0` drops / `0` late**, `G4b_fixed` unchanged.
   - `W8A8` PTQ diagnostic already verified **`88/85` with `FA=1/1`**; switching post-ReLU activations to **`UINT8 [0, 255]`** recovers `+1 bit` at zero SRAM cost before moving to final QAT/RTL.

---

### Recommended Immediate Next Experiment
**Candidate 1 (`~28 min` on `dakshlohchab886`, `28.70 h` left):** Run **Stage 1 v2 (`recog-max`)** — `BCWake C56_h24` + **`spike_threshold=0.0`**, **hard-negative confusable oversampling**, **`-6 dB` overlap + DC drift + `0.9×–1.1×` speed aug**, **zero cut loss** — targeting **`≥93–96/103` @ `FA≤1`**, **then** attach the tiny **`16 ms`-hop Conditional Endpoint Verifier** (`~2k` params, trained in `~15 min` on top of frozen Stage 1 v2!).

*Please confirm if you want me to implement & launch **Stage 1 v2 (`recog-max`) + Conditional Endpoint Verifier** on `dakshlohchab886`, and whether to keep `p14` strictly supplemented by the `unambiguous_incomplete` tier (recommended) or also optimize against faint-tail cuts.*
