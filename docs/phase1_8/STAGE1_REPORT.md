# SENTINEL — Phase 1.8 Stage 1 Training Report

**Run:** `dakshlohchab886/sentinel-1-8-stage-1-bc-resnet` (`is_private: true`, Tesla T4, `30.08 min` / `1,805.0 s`)  
**Code:** branch `exp/p18-recog-first`, commit `b9d03cc` (core model/loss/config `14e194b`, analysis CLI `b32c87d`)  
**Model:** `BCWake C56_h24` (`28,881` deployed params, `30,876` train, `RF=63` frames / `1,008 ms`, `taps=(12,8,4,0)`)  
**Objective:** Stage 1 recognition-first (`cut_weight=0.0`, `pair_rank_weight=0.0`, `FrontV2` `1e-6` floor + train-only `fit_active`)  
**Result:** **Stage 1 intermediate milestone `≥85/103` @ `≤1 FA/h` MET at epoch 40 (`89 / 88 / 87`)** — `+10/+11/+18` over `p17_base_e40` and `+18/+17/+17` over `p17b_exp18`!

> [!IMPORTANT]
> **Quota status on `dakshlohchab886`:** `1,805.0 s` (`30.08 min`) used / `108,000 s` (`30.00 h`) total → **`29.50 h` remaining** (resets `2026-12-26T00:00:00Z`).  
> **Local archives preserved:** `/home/antigravity/sentinel17_baseline/p18_stage1_out/SENTINEL18/p18_stage1_bcresnet_recog/` (`epoch_{10..60}.pt`, `.sha256`, `dev_{20,40,60}/`, `preflight.json`, `front_stats.json`, `history.json`, `status.json`, `run.log`, `private_full_bundle.zip`, `summary_bundle.zip`).

---

## 1. GPU Preflight & Training Health

| Check | Measured Value | Status |
|---|---|---|
| Train / Dev SHA-256 & leakage | `84,843` / `5,398` files, disjoint noise (`dude_miaowing`, `exercise_bike`, `white_noise` vs `running_tap`) | **PASS** |
| Loss policy guard | `cut_weight=0.0`, `pair_rank_weight=0.0` | **PASS** |
| Single-batch preflight (no step) | `loss=3.995`, finite `grad_norm=7.906` | **PASS** |
| `FrontV2 (1e-6)` train-only norm | `97,792` frames (`80.5%` active), `mean_med=-6.29`, **`std_med=3.26` bits** (vs `13.67–15.36` old!) | **PASS** |
| GPU `CacheP18` vs `dense_p18` parity | `clean`, `+10`, `W3`: **`max_error = 1.49e-08`** (`128/157/381` gated ticks / `461`) | **PASS** |
| Peak CUDA VRAM | **`672.21 MB`** | **PASS** |
| Checkpoint save/reload round-trip | **`max_diff = 0.0`** | **PASS** |
| Score range / saturation (`ep=40`) | `(-8.45, +10.09)` inside `[-12, +16]` (`saturation = False`) | **PASS** |
| Epoch speed | **`13.4 s/ep`** (preload `654.0 s`; `60` ep training `~13.4 min`; total `30.08 min`) | **PASS** |

---

## 2. Controlled Comparison vs `p17_base_e40` and `p17b_exp18`

Computed under identical `sentinel/p17/evaluate.py` matching rules (`match14 [-128, +512] ms`), frozen `p14` cuts (`n=103`), and verified `0`-mismatch CLI [p18_compare.py](file:///home/antigravity/DakshLohchab/sentinel-asic/scripts/p18_compare.py).

| Limit | Model | Cutoff | Cont Hits (`c/20/10/0/-5`) | `G4b_fixed` Hits (`c/20/10/0/-5`) | Worst FA (`c/f`) | Frozen `p14` Cuts (`ab/co`) |
|---|---|---:|---|---|---:|---:|
| **`FA/h ≤ 0`** | `p17_base_e40` | `3.625` | `79 / 73 / 69 / 39 / 10` | `79 / 73 / 69 / 35 / 2` | `0/0` | `11 / 24` |
| **`FA/h ≤ 0`** | `p17b_exp18_e100` | `5.750` | `43 / 44 / 43 / 18 / 5` | `43 / 44 / 43 / 16 / 2` | `0/0` | `0 / 1` |
| **`FA/h ≤ 0`** | **`p18_e40`** ★ | **`3.500`** | **`78 / 82 / 78 / 68 / 24`** | **`78 / 82 / 78 / 62 / 3`** | **`0/0`** | `66 / 63` |
| **`FA/h ≤ 1`** | `p17_base_e40` | `3.375` | `79 / 77 / 69 / 45 / 12` | `79 / 77 / 69 / 41 / 3` | `1/1` | `11 / 26` |
| **`FA/h ≤ 1`** | `p17b_exp18_e100` | `2.500` | `71 / 71 / 70 / 62 / 39` | `71 / 71 / 70 / 57 / 5` | `1/1` | `9 / 8` |
| **`FA/h ≤ 1`** | `p18_e20` | `2.750` | `82 / 81 / 79 / 58 / 18` | `82 / 81 / 79 / 52 / 2` | `1/1` | `60 / 70` |
| **`FA/h ≤ 1`** | **`p18_e40`** ★ | **`2.125`** | **`89 / 88 / 87 / 76 / 46`** | **`89 / 88 / 87 / 69 / 6`** | **`1/1`** | `85 / 84` |
| **`FA/h ≤ 1`** | `p18_e60` | `3.000` | `84 / 84 / 83 / 74 / 34` | `84 / 84 / 83 / 68 / 4` | `1/1` | `76 / 73` |
| **`FA/h ≤ 5`** | `p17_base_e40` | `2.750` | `79 / 79 / 75 / 62 / 18` | `79 / 79 / 75 / 57 / 3` | `5/5` | `12 / 34` |
| **`FA/h ≤ 5`** | `p17b_exp18_e100` | `1.625` | `74 / 74 / 74 / 71 / 48` | `74 / 74 / 74 / 65 / 6` | `4/4` | `9 / 12` |
| **`FA/h ≤ 5`** | **`p18_e40`** ★ | **`1.500`** | **`89 / 91 / 89 / 77 / 54`** | **`89 / 91 / 89 / 70 / 6`** | **`5/4`** | `91 / 89` |
| **`FA/h ≤ 10`** | `p17_base_e40` | `2.250` | `81 / 83 / 78 / 65 / 26` | `81 / 83 / 78 / 60 / 5` | `10/10` | `18 / 42` |
| **`FA/h ≤ 10`** | `p17b_exp18_e100` | `0.625` | `76 / 77 / 78 / 75 / 65` | `76 / 77 / 78 / 69 / 8` | `9/7` | `13 / 17` |
| **`FA/h ≤ 10`** | **`p18_e60`** | **`1.125`** | **`91 / 93 / 89 / 77 / 61`** | **`91 / 93 / 89 / 70 / 6`** | **`8/7`** | `94 / 88` |

### Deployed `wake` Head vs Training-Only `aux` Head (`/103`)

| Model | `aux` Top-1 | Deployed `wake ≥ 0.0` | Deployed `wake ≥ c (FA≤1)` | `W3_AUC` (`c/20/10`) | `W2_AUC` (`c/20/10`) |
|---|---:|---:|---:|---|---|
| `p17_base_e40` | `96` | *n/a* | *n/a* | `0.994` avg | `0.996` avg |
| `p17b_exp18_e100` | `87` | *n/a* | *n/a* | — | — |
| `p18_e20` | `100` | `95` | `77` | — / — / `0.999` | — |
| **`p18_e40`** ★ | **`100`** | **`96` (`93.2%`)** | **`83` (`80.6%`)** | **`0.9997 / 0.9998 / 0.9995`** | **`0.9998 / 0.9999 / 0.9997`** |
| `p18_e60` | **`102` (`99.0%`)** | `95` | `77` | — / — / `0.999` | — |

![Phase 1.7 / 1.7b / 1.8 Dev Comparison](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/49d73768-aa4a-4177-95a6-3800387c7db1/p18_s1_eval/p18_stage1_compare.png)

---

## 3. Duration, Scene, Latency & `G4b_fixed` Breakdown (`FA/h ≤ 1`)

- **Short (`<350 ms`, `n=10`) & Long (`≥800 ms`, `n=12`) recovery (`clean / +20 / +10`):**
  - `p17_base_e40`: `<350 ms` = **`1 / 1 / 1`**, `350–650` = `61 / 61 / 54`, `650–800` = `11 / 10 / 10`, `≥800 ms` = **`6 / 5 / 4`** (`lat p50/p90`: `85/208`, `82/197`, `82/171 ms`).
  - `p17b_exp18_e100`: `<350 ms` = **`1 / 1 / 1`**, `350–650` = `55 / 54 / 55`, `650–800` = `11 / 12 / 12`, `≥800 ms` = **`4 / 4 / 2`** (`122/214`, `122/208`, `112/193 ms`).
  - **`p18_e40`**: `<350 ms` = **`6 / 4 / 3` (`4.3×` avg!)**, `350–650` = **`62 / 61 / 62`**, `650–800` = **`13 / 14 / 13` (`95%`!)**, `≥800 ms` = **`8 / 9 / 9` (`+30 pp` vs `p17`, `+44 pp` vs `exp18`!)** (`lat p50/p90`: `94/204`, `108/204`, `88/186 ms`).
- **Scene hits (`p18_e40`, `clean / +20 / +10`):** `fragment 8/9/9 (of 9)` | `interrupt 17/15/16 (17)` | `late 8/9/7 (9)` | `overlap 5/6/6 (9)` | `pair 30/30/30 (34)` | `single 13/11/11 (17)` | `transient 8/8/8 (8)`.
- **`sup=0` decoder-suppressed misses** across all primary conditions!
- **`G4b_fixed` FFT savings (`0.00 pp` primary gate loss!):** `silence 100.0%` (`0.00%` duty), `W0 100.0%` (`0.04%`), `W1 85.0%` (`9.68%`), `W2 74.8%` (`20.13%`), `W3 16.3%` (`57.44%`), `clean/+20/+10`: **`59.5% / 58.3% / 56.8%`**, `0 dB`: `66.0%`, `-5 dB`: `95.9%`.
- **Supplementary fragment tiers (`p18_e40 @ c=2.125`, no cut loss yet):** `unambiguous_incomplete` (`n=46`) already separates at **`AUC = 0.828` (aborted) / `0.784` (continued)** (`38/40` triggered); `faint_tail` (`n=8`) `7/7` (`AUC 0.625`); `nearly_complete` (`n=30`) `25/25` (`AUC 0.560/0.616`); `empty_prefix` (`n=1`) `0/0`.

---

## 4. Forensic Root-Cause Verification (What Improved vs What Remains)

1. **Every Phase 1.8 hypothesis was validated:** The entire `Recall vs FA/h` Pareto frontier jumped `+10 to +20` hits across `FA=0..200`, `iso(aux)` climbed `87 → 96 → 102/103`, `2c727642` (`150 ms` & `990 ms`) and `b0c0197e` (`peak=0.995`) are now **FIXED** in clean, and `forward/067f61e2` fell out of the top `W2`/`W3` spikes.
2. **All `14` remaining `clean` misses at `p18_e40 @ c=2.125` (`sup=0`):**
   - `2` severe negative-SIR overlaps (`#89` `-14.1 dB`, `#17` `-2.3 dB`) + `1` near-0 dB censored overlap (`#77` `+0.4 dB`).
   - `1` 80 ms dead-zero source defect (`#73` `02e42bed`), `1` 10.1 dB DC/hum-buried quiet clip (`#14` `5b32733e`).
   - **`5` clean (`8` in `+20`, `7` in `+10`) are already positive (`0 ≤ pk < 2.125`) — purely `W3`-threshold-limited!**
3. **Why `ep=60` dropped `89/88/87 → 84/84/83` despite better bulk tails & `iso(aux)=102/103`:**
   - Bulk `p99.9` tails **improved** (`W3 -0.122 → -0.295`, `W2 -0.286 → -0.672`, `W1 -1.433 → -1.770`), and `e60 @ c=2.125` actually hit **`[90, 89, 86]`**.
   - **Only 2 high-SNR (`20 dB`) single-spike outliers** (`bird/5fadb538_0`: `3.26→4.39`, `learn/a9ca1818_2`: `1.92→2.89`) pushed the `FA≤1` cutoff up from `2.125 → 3.000`!

---

## 5. Hardware Feasibility Audit (`p18-hw-audit`, Board `#21` & `#28`)

The independent read-only audit caught a real accounting gap in the initial `sentinel/p18/budget.py` (`trans_pw` + `f_dw` MACs counted per output frame instead of per unique input frame) and resolved it cleanly **without modifying `BCWake C56_h24` (`RF=63`, `taps=(12,8,4,0)`, `28,881` params)**:

| Configuration (`1D s-cache`, realistic `7 B/ch` bias+requant, `32-bit` power, `4 B/nz` Mel, `log2` LUT) | SRAM Bytes (`3×32 KiB` slack) | Cold FUSED / CONS (ms) | Warm FUSED / CONS (ms) | Status vs `128 ms` |
|---|---:|---:|---:|---|
| Legacy 1-MAC/cyc @ `10 MHz` | `78,985 B` (`+19,319 B`) | `132.54 / 137.23` | `20.47 / 21.13` | MISS (1-MAC only) |
| **`Opt2a`: 2-MAC/cyc @ `10 MHz`** ★ | **`78,985 B` (`+19,319 B`)** | **`115.06 / 119.75`** | **`17.33 / 18.00`** | **PASS (`8.2–12.9 ms` slack)** |
| **`Opt2c`: 1-MAC/cyc @ `12 MHz`** | **`78,985 B` (`+19,319 B`)** | **`110.45 / 114.36`** | **`17.06 / 17.61`** | **PASS (integer `750 cyc/sample`)** |

*Note: INT8/macro numbers remain analytical projections only (`3 × 32 KiB = 2.82 mm²`); no PTQ/QAT/RTL/P&R verified yet.*

---

## 6. Stage 2a Action Plan (In Progress via Swarm)

Starting from Stage 1's **`epoch_40.pt` (`ema_net`, frozen `FrontV2`)** — NOT from scratch — the swarm is building and verifying:
1. Updated `sentinel/p18/budget.py` matching **`Opt2a` (`1D s-cache`, `2-MAC/cyc @ 10 MHz`)** and honest `1-MAC` comparison.
2. Bounded **Stage 2a** (`configs/p18_stage2a.yaml`, `50` ep × `120` steps, `~22 min` on T4, `dakshlohchab886`):
   - **Continuous-bed paired `(full, cut)` training probes** (no digital-zero cliffs; skips `<640` rem / `<0.015` `rm_rms` in *training* cut loss only — frozen `p14` evaluation unchanged!).
   - **Gentle cut + pair-ranking (`cut_weight=0.35`, `pair_rank_weight=0.20`, margin `3.5`)** — keeping cut share well under `45%` (vs `exp18`'s `56.4%`).
   - **Outlier spike damping (`spike_weight=0.25`)** targeting `20 dB` `bird`/`learn`/`go`/`five` spikes so `FA≤1` stays tight near `c=2.0`.
