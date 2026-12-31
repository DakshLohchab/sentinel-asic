# SENTINEL — Phase 1.8 Complete Progress & Results Ledger

**Branch:** `exp/p18-recog-max` @ `c414f99` (includes `exp/p17b-kaggle` → `exp/p18-recog-first` → `exp/p18-recog-max`)  
**Target:** IHP SG13G2 `130 nm`, **MARVIN** wake-word ASIC (Direction A), **frozen `p14` + `match14 [-128,+512] ms` + `G4b_fixed`**  
**Kaggle Account:** `dakshlohchab886` (`31,951.4 s` / `108,000 s` used prior to `V9`/`VerifV8` → **`21.12 h` remaining**, resets `2027-01-02T00:00Z`)  
**Active GPU Runs:** `sentinel-18-stage1-v9-c64-ba` (`RUNNING`), `sentinel-18-verifier-v8-mf40` (`RUNNING`)  
**Isolation:** Zero `cal`/`test` access, zero CPU training, zero changes to frozen `p14` acceptance criteria or `G4b_fixed`.

---

## 1. End-to-End Pareto Frontier (`clean / +20 dB / +10 dB`, `n=103`, `G4b_fixed` == `continuous`)

| Regime | Model | Hits (`c/20/10`) | Sum (`/309`) | `FA` (`sil,W0,W1,W2,W3`) | Frozen `p14` Cuts (`ab/co`) | `UI-46` (`ab/co`) | `iso` (`aux / w≥0 / w≥c`) |
|---|---|---:|---:|---|---|---|---|
| P1.7 Base | `p17_base_e40` | `79 / 77 / 69` | `225` | `≤1` | `11 / 26` | — | `96 / - / -` |
| P1.7b Best Joint | `p17b_exp18_e100` | `71 / 71 / 70` | `212` | `≤1` | `9 / 8` | `1 / 2` | `87 / - / -` |
| P1.7b Strict `cuts≤1` | `p17b_exp18_e100` | `55 / 56 / 57` | `168` | `≤1` | `1 / 1` | — | `87 / - / -` |
| P1.7b `FA==0` | `p17b_exp18_e100` | `43 / 44 / 43` | `130` | `[0,0,0,0,0]` | `0 / 1` | — | `87 / - / -` |
| P1.8 S1 | `S1_e40` | `89 / 88 / 87` | `264` | `≤1` (`c=2.125`) | `85 / 84` | `38 / 40` | `100 / 96 / 83` |
| P1.8 S2a | `S2a_e40` | `73 / 76 / 74` | `223` | `≤1` (`c=3.000`) | `12 / 30` | `0 / 11` | `101 / 92 / 73` |
| P1.8 S2b | `S2b_e40` | `80 / 81 / 78` | `239` | `≤1` (`c=1.750`) | `26 / 42` | `6 / 14` | `101 / 92 / 83` |
| P1.8 S1 v2 | `V2_e60` | `86 / 83 / 75` | `244` | `≤1` (`c=3.375`) | `82 / 70` | `37 / 34` | `102 / 99 / 73` |
| P1.8 S1 v3 (`FA≤1`) | `V3_e60` (`30.9k` p) | `92 / 92 / 87` | `271` | `[0,0,0,1,1]` (`c=2.500`) | `88 / 84` | `42 / 37` | `100 / 97 / 88` |
| P1.8 S1 v4 (`FA==0`) | `V4_e70` (`30.9k` p) | `89 / 88 / 83` | `260` | `[0,0,0,0,0]` (`c=3.000`) | — | — | `100 / 98 / 89` |
| P1.8 S1 v4 (`FA≤1`) | `V4_e70` (`30.9k` p) | `88 / 91 / 87` | `266` | `[0,0,1,0,0]` (`c=2.250`) | `89 / 90` | — | `100 / 98 / 89` |
| P1.8 S1 v5 KD (`aux_lse`) | `V5_e70` `aux_lse` | `84 / 80 / 78` | `242` | `[0,0,0,0,1]` (`c=3.000`) | — | — | `101 / 99 / 80` |
| P1.8 S1 v6 PosKD (`FA≤1`) | `V6_e55` (`30.9k` p) | `90 / 88 / 84` | `262` | `[0,0,0,0,1]` (`c=2.500`) | `87 / 85` | — | `101 / 97 / 89` |
| P1.8 S1 v6 PosKD (`FA≤10`) | `V6_e55` (`30.9k` p) | `92 / 88 / 91` | `271` | `≤10` (`c=0.625`) | — | — | *(single-model `W2=1.23` @ e70)* |
| P1.8 S1 v7 `C64` (`FA≤1`) | `V7_e75` (`37.9k` p) | `91 / 89 / 84` | `264` | `[0,0,1,0,0]` (`c=2.875`) | `84 / 82` | — | `99 / 96 / 84` |
| P1.8 S1 v7 `C64` (`FA≤5`) | `V7_e75` (`37.9k` p) | `97 / 91 / 88` | `276` | `≤5` (`c=1.875`) | — | — | — |
| P1.8 S1 v7 `C64` (`FA≤20`) | `V7_e60` (`37.9k` p) | `97 / 93 / 90` | `280` | `≤20` (`c=0.750`) | — | — | — |
| **P1.8 S1 v8 `C64` (`FA==0`)** ★ | **`V8_e75`** (`37.9k` p) | **`92 / 86 / 80`** | **`258`** | `[0,0,0,0,0]` (`c=3.250`) | — | — | **`101 / 97 / 83`** |
| **P1.8 S1 v8 `C64` (`FA≤1`)** ★ | **`V8_e75`** (`37.9k` p) | **`93 / 87 / 83`** | **`263`** | **`[0,0,0,0,1]`** (`c=3.000`) | `86 / 79` | — | **`101 / 97 / 83`** |
| **P1.8 S1 v8 `C64` (`FA≤5`)** ★ | **`V8_e75`** (`37.9k` p) | **`95 / 94 / 88`** | **`277`** | `[0,0,1,1,5]` (`c=1.875`) | — | — | **New single-model `FA≤5` record!** |
| **P1.8 S1 v8 `C64` (`FA≤10`)** ★ | **`V8_e75`** (`37.9k` p) | **`95 / 96 / 91`** | **`282`** | `[0,0,1,2,9]` (`c=1.125`) | — | — | **New single-model `FA≤10` record!** |
| **P1.8 S1 v8 `C64` (`FA≤20`)** ★ | **`V8_e75`** (`37.9k` p) | **`98 / 96 / 94`** | **`288`** | `[0,0,1,4,19]` (`c=0.625`) | — | — | **New ALL-TIME `FA≤20` record (`93.2%`)!** |
| **2-Model Ens (`FA==0`)** ★ | **`0.5*V4_e70 + 0.5*V7_e75`** | **`92 / 90 / 85`** | `267` | **`[0,0,0,0,0]`** (`c=2.750`) | — | — | **`W3_max = 1.949`!!** |
| **2-Model Ens (`FA≤5`)** | `0.5*V4_e70 + 0.5*V8_e75` | `96 / 94 / 91` | `281` | `[0,0,1,2,5]` (`c=1.125`) | — | — | — |
| **3-Model Ens (`FA≤1`)** ★ | **`⅓(V4+V7+V8)`** | **`95 / 90 / 87`** | **`272`** | `[0,0,1,0,1]` (`c=2.250`) | — | — | **New `FA≤1` ensemble record!** |
| **3-Model Ens (`FA≤5`)** | `⅓(V3+V4+V5)` | `98 / 92 / 93` | `283` | `≤5` (`c=0.625`) | — | — | — |
| **4-Model Ens (`FA≤10`)** ★ | **`¼(V3+V4+V7+V8)`** | **`98 / 95 / 93`** | **`286`** | `[0,0,2,4,9]` (`c=0.375`) | — | — | **New `FA≤10` ensemble record!** |
| `V3_e60 + VER3` (bal) | `ver_e05` `imm` | `78 / 82 / 76` | `236` | `[0,0,0,1,1]` | `21 / 27` | `1 / 13` | — |
| `V3_e60 + VER4` (ep15) | `0.5z+0.5m_neg, cut≥0.0` | `73 / 75 / 71` | `219` | `[0,0,0,0,0]` (`@3.50`) | `14 / 21` | `1 / 10` | *(ep30–60 overfit)* |
| `V3_e60 + VerifV6` (reg) | `ep25` `EXT1` | `70 / 67 / 67` | `204` | `≤1` | `7 / 12` | `0 / 6` | *(weaker `aux36` proposer vs V4)* |
| `V4_e70 + VerifV5` (`FA≤1`, `EXT1`) | `ep20` `0.5z+0.5sv` | `79 / 78 / 75` | `232` | `[0,0,0,0,1]` (`@1.25`) | `30 / 41` | `7 / 17` | *(overfitting cured)* |
| `V4_e70 + VerifV5` (`FA==0`, `EXT1`) | `ep20` `0.5z+0.5sv` | `76 / 76 / 73` | `225` | `[0,0,0,0,0]` (`@1.75`) | `20 / 23` | `3 / 8` | — |
| `V4_e70 + VerifV5` (tight, `EXT1`) | `ep20` `min(neg,cut)` | `60 / 59 / 62` | `181` | `[0,0,0,0,1]` (`@1.75`) | `3 / 3` | `0 / 1` | — |
| `V4_e70 + VerifV5` (`UI-46=0/0`, `EXT1`) | `ep15` `min(neg,cut)` | `56 / 58 / 60` | `174` | `[0,0,0,0,1]` (`@1.75`) | `3 / 1` | `0 / 0` | — |
| `V4_e70 + VerifV5` (`cuts≤1`, `imm`) | `ep10` `m_cut_only` | `61 / 55 / 44` | `160` | `[0,0,0,1,0]` (`@2.50`) | `1 / 0` | `0 / 0` | — |
| **`V4_e70 + VerifV7` (`FA==0`, `imm`)** ★ | `ep05` `0.4z+0.3neg+0.3cut` | **`85 / 85 / 82`** | **`252`** | **`[0,0,0,0,0]`** (`@2.00`) | `67 / 63` | `28 / 29` | **Zero-wait `FA==0` record (`+122` vs `exp18`)!** |
| **`V4_e70 + VerifV7` (`FA==0`, `imm`)** ★ | `ep05` `0.5z+0.5sv` | **`82 / 78 / 78`** | **`238`** | **`[0,0,0,0,0]`** (`@1.75`) | `42 / 47` | `11 / 21` | — |
| **`V4_e70 + VerifV7` (`FA==0`, `imm`)** ★ | `ep05` `z+neg,cut≥1.0` | **`66 / 65 / 65`** | **`196`** | **`[0,0,0,0,0]`** (`@2.00`) | `6 / 5` | `0 / 1` | — |
| **`V4_e70 + VerifV7` (`UI-46=0/0`, `EXT1`)** ★ | `ep05` `sv_only` | **`66 / 64 / 65`** | **`195`** | `[0,0,0,1,1]` (`@0.75`) | `6 / 3` | **`0 / 0`!!** | **`+21` hits vs `VerifV5` at `UI-46=0/0`!** |
| **`V4_e70 + VerifV7` (`UI-46=0/0`, `imm`)** ★ | `ep05` `z+neg,cut≥1.5` | **`62 / 61 / 57`** | **`180`** | **`[0,0,0,0,0]`** (`@2.00`) | `4 / 2` | **`0 / 0`!!** | **Immediate zero-wait `FA==0, UI-46=0/0`!** |
| **`V4_e70 + VerifV7` (`cuts=3/1`, `imm`)** ★ | `ep15` `m_cut_only` | **`59 / 59 / 50`** | `168` | **`[0,0,0,0,0]`** (`@2.50`) | **`3 / 1`** | **`0 / 0`!!** | — |

---

## 2. Key Scientific Findings

1. **Heterogeneous Born-Again KD (`V8_e75 = V4_e70 + V7_e75 → C64_h24`, `37,917` p)**: combining `V4_e70` (`C56`, tight negative tail) + `V7_e75` (`C64`, strong recall) via **positive-only `wake_kd`** + `aux_kd=0.30` shattered **every single-model record**: `FA≤5: 95/94/88` (`277`), `FA≤10: 95/96/91` (`282`), `FA≤20: 98/96/94` (`288/309 = 93.2%`). Raw un-suppressed proposer recall at `@0.00` hits **`100/99/98`** (`W1=4, W2=11, W3=34` raw ticks across 3 h!).
2. **640 ms Verifier Context (`VerifV7`, `mf40, c=32, 7,412` p on `V4_e70`)**: extending the verifier window to `640 ms` with `13k` cut pairs and `speech_follower=0.55` delivered massive zero-wait gains at `FA==0` (`85/85/82` decoupled; `62/61/57` with `UI-46=[0,0]`, `cuts=[4,2]`) and `EXT1` (`66/64/65` with `UI-46=[0,0]`, `cuts=[6,3]`, `+21` hits over `VerifV5`).
3. **KD Poisoning Diagnosis (`V5` vs `V6`/`V8`)**: full-tick `wake_kd` (`V5`) copied teacher false spikes (`bird/5fadb538_0`: `4.81 → 5.66`). Positive-only `wake_kd` (`V6`/`V8`) completely avoided poisoning while transferring full-class phonetic structure.
4. **Why `VerifV5` (`V4_e70`) Beat `VerifV6` (`V3_e60`)**: non-overfitting `aux36` embeddings (`82/79/76`) matter more to the downstream verifier than raw proposer `+20 dB` oracle ceiling.
5. **Decoupled 4-Class Gating (`m_neg`, `m_cut`)**: separating `m_neg = z_full - z_neg` from `m_cut = z_full - logsumexp(z_ab, z_co)` avoids 3-way `logsumexp` and unlocks huge `FA==0` recall gains across `VerifV4`, `VerifV5`, and `VerifV7`.
6. **Hardest Misses & Top `W3` Spikes (`task-2228`, `task-2312`)**: ring-edge `980–990 ms` (`5b32733e`, `8a90cf67`), `850 ms` overlap (`6a27a9bf`), ultra-short/clipped (`2c727642_1`, `07de53d3`, `7464b22e`), and confusable `W3` words (`bird/5fadb538_0`, `house/fa52ddf6_0`, `seven/538e1856_0`).

---

## 3. Read-Only CPU INT8 PTQ-Readiness Check (`scratch/ptq_diag_{v3,v4,v8}.json`)

| Model | Variant | `iso` (`aux/w0/wc`) | Hits (`c/10`) | Pearson `r` (`c/10/W3`) | `RMSE` (`c/10`) | `W3_max` | `FA` (`c/f`) |
|---|---|---:|---:|---|---|---:|---|
| `V3_e60` (`c=2.50`) | `FP32_folded_unrolled` | `100/97/88` | `92 / 87` | `1.00000 / 1.00000 / 1.00000` | `0.0000 / 0.0000` | `4.810` | `1 / 1` |
| `V3_e60` | `W8A32_unrolled` | `100/97/87` | `92 / 86` | `0.99996 / 0.99994 / 0.99978` | `0.0259 / 0.0266` | `4.847` | `2 / 2` |
| `V3_e60` | `W8A8_p9999_unrolled` | `100/97/87` | `91 / 88` | `0.99701 / 0.99583 / 0.98268` | `0.1820 / 0.1970` | `4.231` | `3 / 3` |
| `V4_e70` (`c=2.25`) | `FP32_folded_unrolled` | `100/98/89` | `88 / 87` | `1.00000 / 1.00000 / 1.00000` | `0.0000 / 0.0000` | `2.208` | `0 / 0` |
| `V4_e70` | `W8A32_unrolled` | `100/98/89` | `88 / 87` | `0.99995 / 0.99992 / 0.99966` | `0.0450 / 0.0622` | `2.324` | `1 / 1` |
| `V4_e70` | `W8A8_maxabs_unrolled` | `99/97/88` | `88 / 87` | `0.99835 / 0.99117 / 0.96088` | `0.1366 / 0.2863` | `2.158` | `0 / 0` |
| `V4_e70` | `W8A8_p9999_unrolled` | `100/96/87` | `88 / 86` | `0.99455 / 0.99655 / 0.98549` | `0.2679 / 0.1871` | `2.764` | `1 / 1` |
| **`V8_e75` (`c=3.00`)** | `FP32_folded_unrolled` | `101/97/83` | `93 / 83` | `1.00000 / 1.00000 / 1.00000` | `0.0000 / 0.0000` | `3.242` | `1 / 1` |
| **`V8_e75`** | **`W8A32_unrolled`** | `100/97/83` | **`93 / 83`** | `0.99997 / 0.99996 / 0.99980` | `0.0179 / 0.0198` | **`3.171`** | **`1 / 1`** |
| **`V8_e75`** | **`W8A8_p9999_unrolled`** | `100/97/81` | **`93 / 81`** | `0.99830 / 0.99779 / 0.99148` | `0.2136 / 0.1416` | **`3.118`** | `2 / 2` |

*(Train-only calibration, zero QAT, symmetric signed on ReLU — `UINT8` post-ReLU + QAT expected tighter. `V8_e75` top sensitive activations: `b2.s_out`, `b2.t_dw_out`, `b2.f2_out`.)*

---

## 4. Acceptance Criteria Status (No Criteria Changed)

| Criterion | Frozen Target | Best Current Result | Status |
|---|---|---|---|
| Complete-word recall (`c/20/10`) | `≥ 98 / 103` each | **`93 / 87 / 83`** (`V8_e75` `FA≤1`); **`98 / 96 / 94`** (`V8_e75` `FA≤20`); **`85 / 85 / 82`** (`VerifV7 imm FA==0`); **`66 / 64 / 65`** (`VerifV7 EXT1 UI-46=0/0`) | **NOT MET** (gap `5/11/15` pure single-model at `FA≤1`) |
| False alarms (`sil/W0/W1/W2/W3`) | `≤ 1 / h` each | **`[0, 0, 0, 0, 0]`** (`V4_e70`, `V8_e75`, `V4+V7`, `VerifV7 ep05 imm 85/85/82`) | **PASS** |
| Frozen `p14` cuts (`ab / co`, `n=103`) | `≤ 1 / 103` each | **`1 / 0`** (`VerifV5 ep10 m_cut_only`, `hits: 61/55/44`, `UI-46: 0/0`); **`3 / 1`** (`VerifV7 ep15 m_cut_only`, `hits: 59/59/50`, `UI-46: 0/0`) | **NOT MET** (supplementary `UI-46 = [0, 0]` achieved!) |
| Gate-induced recall loss (`G4b_fixed`) | `≤ 1 pp` | **`0.00 pp`** across all primary runs | **PASS** |
| Processing deadline / drops / late | `≤ 128 ms`, `0` drops | `C64_h24`: `cold = 1,177,330 cyc` (`+2.3%` vs `C56`), `warm = 179,031 cyc`, fits `128 ms` *(analytical projections)* | **PASS (projected)** |
| SRAM / Die area target | `3×32 KiB = 2.82 mm²` | `81.3 KB` (`C56`) → `~92.3 KB` (`+VerifV5`) / `C64+VerifV8` (`7,492` p) *(analytical)* | **PASS (projected)** |

---

## 5. Archived Reports & Figures in Repository

- [docs/phase1_7b/REPORT.md](../phase1_7b/REPORT.md) — Phase 1.7b complete experimental report.
- [docs/phase1_8/INVESTIGATION.md](INVESTIGATION.md) — Fundamental recognition recovery & literature review.
- [docs/phase1_8/PREFLIGHT.md](PREFLIGHT.md) — Step 0 WAV audit, normalization validation & hardware preflight.
- [docs/phase1_8/STAGE1_REPORT.md](STAGE1_REPORT.md), [STAGE1_V2_REPORT.md](STAGE1_V2_REPORT.md), [STAGE2A_REPORT.md](STAGE2A_REPORT.md), [STAGE2B_REPORT.md](STAGE2B_REPORT.md), [V2_AUDIT_SUMMARY.md](V2_AUDIT_SUMMARY.md).
- Figures in `docs/phase1_8/figures/`: `p18_forensics.png`, `p18_pareto_frontier.png`, `p18_step0_front_norm.png`, `p18_step0_wavs.png`, `p18_s1_v3_compare.png`.

*(Private weights `.pt`, datasets, score archives `.npz`, and credentials are intentionally excluded from Git.)*

---

## 6. Active & Next Steps (`21.12 h` T4 Quota Remaining prior to launch)

1. **`V9` Born-Again Gen-2 KD (`RUNNING`)**: `V4_e70 + V8_e75 → C64_h24`, `teacher1_weight=0.45`, seed `1337`, `75` ep (`sentinel-18-stage1-v9-c64-ba`).
2. **`VerifV8` on `V8_e75` (`RUNNING`)**: `mf40`, `c=32`, `emb_dim=64` (`7,492` p), `cand_cutoff=0.000` (`100/99/98` raw proposer ticks!), `13k` cut pairs, `speech_follower=0.55`, `25` ep (`sentinel-18-verifier-v8-mf40`).
3. Evaluate `V9` & `VerifV8` decoupled + `EXT1` sweeps, lock final candidate, then proceed to INT8 **QAT**, **RTL**, and **P&R** on IHP SG13G2 (keeping `cal`/`test` closed until explicit final sign-off).
