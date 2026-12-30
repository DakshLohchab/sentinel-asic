# SENTINEL — Phase 1.8 Complete Progress & Results Ledger

**Branch:** `exp/p18-recog-max` (includes `exp/p17b-kaggle` → `exp/p18-recog-first` → `exp/p18-recog-max`)  
**Target:** IHP SG13G2 `130 nm`, **MARVIN** wake-word ASIC (Direction A), **frozen `p14` + `match14 [-128,+512] ms` + `G4b_fixed`**  
**Kaggle Account:** `dakshlohchab886` (`26,934.4 s` / `108,000 s` used → **`22.52 h` remaining**, resets `2027-01-02T00:00Z`)  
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
| **P1.8 S1 v3 (`FA≤1`)** ★ | **`V3_e60`** (`30.9k` p) | **`92 / 92 / 87`** | **`271`** | **`[0,0,0,1,1]`** (`c=2.500`) | `88 / 84` | `42 / 37` | `100 / 97 / 88` |
| **P1.8 S1 v4 (`FA==0`)** ★ | **`V4_e70`** (`30.9k` p) | **`89 / 88 / 83`** | **`260`** | **`[0,0,0,0,0]`** (`c=3.000`) | — | — | `100 / 98 / 89` |
| P1.8 S1 v4 (`FA≤1`) | `V4_e70` (`30.9k` p) | `88 / 91 / 87` | `266` | `[0,0,1,0,0]` (`c=2.250`) | `89 / 90` | — | `100 / 98 / 89` |
| P1.8 S1 v5 KD (`aux_lse`) | `V5_e70` `aux_lse` | **`84 / 80 / 78`** | `242` | `[0,0,0,0,1]` (`c=3.00`) | — | — | **`101 / 99 / 80`** |
| P1.8 S1 v6 PosKD (`FA≤1`) | `V6_e55` (`30.9k` p) | `90 / 88 / 84` | `262` | `[0,0,0,0,1]` (`c=2.500`) | `87 / 85` | — | `101 / 97 / 89` |
| P1.8 S1 v6 PosKD (`FA≤10`) | `V6_e55` (`30.9k` p) | `92 / 88 / 91` | `271` | `≤10` (`c=0.625`) | — | — | *(single-model `W2=1.23` @ e70)* |
| **P1.8 S1 v7 `C64` (`FA≤1`)** | **`V7_e75`** (`37.9k` p) | `91 / 89 / 84` | `264` | **`[0,0,1,0,0]`** (`c=2.875`) | `84 / 82` | — | `99 / 96 / 84` |
| **P1.8 S1 v7 `C64` (`FA≤5`)** ★ | **`V7_e75`** (`37.9k` p) | **`97 / 91 / 88`** | **`276`** | `≤5` (`c=1.875`) | — | — | **New single-model `FA≤5` record!** |
| **P1.8 S1 v7 `C64` (`FA≤20`)** ★ | **`V7_e60`** (`37.9k` p) | **`97 / 93 / 90`** | **`280`** | `≤20` (`c=0.750`) | — | — | **New single-model `FA≤20` record!** |
| **2-Model Ens (`FA==0`)** ★ | **`0.5*V4_e70 + 0.5*V7_e75`** | **`92 / 90 / 85`** | **`267`** | **`[0,0,0,0,0]`** (`c=2.750`) | — | — | **`W3_max = 1.949`!!** |
| **2-Model Ens (`FA≤1`)** ★ | **`0.5*V4_e70 + 0.5*V7_e75`** | **`93 / 90 / 87`** | **`270`** | **`[0,0,1,0,0]`** (`c=2.000`) | — | — | — |
| **3-Model Ens (`FA≤5`)** ★ | **`⅓(V3+V4+V5)`** | **`98 / 92 / 93`** | **`283`** | `≤5` (`c=0.625`) | — | — | **First `98/103` (`95.1%`) clean!** |
| `V3_e60 + VER3` (bal) | `ver_e05` `imm` | `78 / 82 / 76` | `236` | `[0,0,0,1,1]` | `21 / 27` | `1 / 13` | — |
| `V3_e60 + VER4` (ep15) | `0.5z+0.5m_neg, cut≥0.0` | `73 / 75 / 71` | `219` | `[0,0,0,0,0]` (`@3.50`) | `14 / 21` | `1 / 10` | *(ep30–60 overfit)* |
| `V3_e60 + VerifV6` (reg) | `ep25` `EXT1` | `70 / 67 / 67` | `204` | `≤1` | `7 / 12` | `0 / 6` | *(weaker `aux36` proposer vs V4)* |
| **`V4_e70 + VerifV5` (`FA≤1`, `EXT1`)** ★ | `ep20` `0.5z+0.5sv` | **`79 / 78 / 75`** | **`232`** | **`[0,0,0,0,1]`** (`@1.25`) | `30 / 41` | `7 / 17` | *(overfitting cured!)* |
| **`V4_e70 + VerifV5` (`FA==0`, `EXT1`)** ★ | `ep20` `0.5z+0.5sv` | **`76 / 76 / 73`** | **`225`** | **`[0,0,0,0,0]`** (`@1.75`) | `20 / 23` | `3 / 8` | **`+95` hits over `exp18` `FA==0`!** |
| **`V4_e70 + VerifV5` (bal, `EXT1`)** ★ | `ep10` `0.5z+0.5neg, cut≥1.5` | **`67 / 62 / 61`** | `190` | **`[0,0,0,0,0]`** (`@1.25`) | **`4 / 3`** | **`0 / 1`** | — |
| **`V4_e70 + VerifV5` (`UI-46=0/0`, `EXT1`)** ★ | `ep15` `min(neg,cut)` | **`56 / 58 / 60`** | **`174`** | **`[0,0,0,0,1]`** (`@1.75`) | **`3 / 1`** | **`0 / 0`!!** | **Beats `exp18` `55/56/57` on all 3!** |
| **`V4_e70 + VerifV5` (tight, `EXT1`)** ★ | `ep20` `min(neg,cut)` | **`60 / 59 / 62`** | **`181`** | **`[0,0,0,0,1]`** (`@1.75`) | **`3 / 3`** | **`0 / 1`** | **`+13` hits over `exp18` `55/56/57`!** |
| **`V4_e70 + VerifV5` (`cuts≤1`, `imm`)** ★ | `ep10` `m_cut_only` | **`61 / 55 / 44`** | `160` | **`[0,0,0,1,0]`** (`@2.50`) | **`1 / 0`** | **`0 / 0`** | — |

---

## 2. Key Scientific Findings

1. **Backbone Scaling (`V7 C64_h24`, `37,917` p, `+23%` params, `+2.3%` cold cycles)**: fits `128 ms` (`cold = 1,177,330 cyc`, `warm = 179,031 cyc`) and immediately sets new single-model records at `FA≤5` (**`97/91/88`**), `FA≤20` (**`97/93/90`**), and `W3 p99.9` (**`-0.350`** at `e45`). Pairing it with `V4_e70` (`0.5*V4+0.5*V7`) pushes **`FA==0` to `92/90/85`** and cuts **`W3_max` below `2.00` (`1.949`)** for the first time.
2. **KD Poisoning Diagnosis (`V5` vs `V6`)**: full-tick `wake_kd` (`V5`) boosted `aux_lse` to `84/80/78` and `iso` to `101/99/80`, but copied teacher false spikes (`bird/5fadb538_0`: `4.81 → 5.66`). Switching to **positive-only `wake_kd`** (`V6`) cut `W3_max` by `-1.51` logits (`5.66 → 4.14`), hit all-time single-model `W2_max = 1.229`, and lifted `FA≤10` to `92/88/91`.
3. **Why `VerifV5` (`V4_e70`) Beat `VerifV6` (`V3_e60`)**: under the identical anti-overfit verifier recipe (`6,968` p, `dropout=0.18, wd=0.01, ls=0.05`, SpecAugment + gain jitter, `n_cut_pairs=11k`, `speech_follower=0.50`), `V4_e70` dramatically beat `V3_e60` (`IMM BOTH cuts≤1`: **`51/47/37`** vs `35/23/7`; `EXT1`: `63/60/61` `UI-46=0/0` vs `70/67/67` `UI-46=0/6`) despite a `-4` lower `+20 dB` oracle ceiling — because `V4_e70`'s non-overfitting `aux36` representation (`82/79/76`) feeds cleaner phonetic embeddings into the verifier.
4. **Decoupled 4-Class Gating (`m_neg`, `m_cut`)**: separating `m_neg = z_full - z_neg` from `m_cut = z_full - logsumexp(z_ab, z_co)` boosted `FA==0` recall by **`+37` hits** over 3-way `logsumexp` `sv_only` (`73/75/71` vs `64/63/55`) on `VerifV4` ep15 and eliminated the 3-way `logsumexp` in favor of simple comparisons.
5. **Hardest Misses & Top `W3` Spikes (`task-2228`, `task-2312`)**:
   - Ring-edge `980–990 ms` (`5b32733e`, `8a90cf67`), `850 ms` overlap (`6a27a9bf`), ultra-short/clipped (`2c727642_1`, `07de53d3`, `7464b22e`), and inter-seed variance.
   - All top `W3` spikes lie inside existing `confusable_words` (`bird/5fadb538_0`, `house/fa52ddf6_0`, `seven/538e1856_0`).

---

## 3. Read-Only CPU INT8 PTQ-Readiness Check (`scratch/ptq_diag_{v3,v4}.json`)

| Model | Variant | `iso` (`aux/w0/wc`) | Hits (`c/10`) | Pearson `r` (`c/10/W3`) | `RMSE` (`c/10`) | `W3_max` | `FA` (`c/f`) |
|---|---|---:|---:|---|---|---:|---|
| `V3_e60` (`c=2.50`) | `FP32_folded_unrolled` | `100/97/88` | `92 / 87` | `1.00000 / 1.00000 / 1.00000` | `0.0000 / 0.0000` | `4.810` | `1 / 1` |
| `V3_e60` | `W8A32_unrolled` | `100/97/87` | `92 / 86` | `0.99996 / 0.99994 / 0.99978` | `0.0259 / 0.0266` | `4.847` | `2 / 2` |
| `V3_e60` | `W8A8_p9999_unrolled` | `100/97/87` | `91 / 88` | `0.99701 / 0.99583 / 0.98268` | `0.1820 / 0.1970` | `4.231` | `3 / 3` |
| `V4_e70` (`c=2.25`) | `FP32_folded_unrolled` | `100/98/89` | `88 / 87` | `1.00000 / 1.00000 / 1.00000` | `0.0000 / 0.0000` | `2.208` | **`0 / 0`** |
| `V4_e70` | `W8A32_unrolled` | `100/98/89` | `88 / 87` | `0.99995 / 0.99992 / 0.99966` | `0.0450 / 0.0622` | `2.324` | `1 / 1` |
| `V4_e70` | **`W8A8_maxabs_unrolled`** | `99/97/88` | **`88 / 87`** | `0.99835 / 0.99117 / 0.96088` | `0.1366 / 0.2863` | **`2.158`** | **`0 / 0`** |
| `V4_e70` | `W8A8_p9999_unrolled` | `100/96/87` | `88 / 86` | `0.99455 / 0.99655 / 0.98549` | `0.2679 / 0.1871` | `2.764` | `1 / 1` |

*(Train-only calibration, zero QAT, symmetric signed on ReLU — `UINT8` post-ReLU + QAT expected tighter.)*

---

## 4. Acceptance Criteria Status (No Criteria Changed)

| Criterion | Frozen Target | Best Current Result | Status |
|---|---|---|---|
| Complete-word recall (`c/20/10`) | `≥ 98 / 103` each | **`92 / 92 / 87`** (`V3_e60` pure); **`93 / 90 / 87`** (`V4+V7` `FA≤1`); **`79 / 78 / 75`** (`VerifV5 EXT1 FA≤1`); **`56 / 58 / 60`** (`UI-46=0/0`) | **NOT MET** (gap `6/6/11` pure single-model) |
| False alarms (`sil/W0/W1/W2/W3`) | `≤ 1 / h` each | **`[0, 0, 0, 0, 0]`** (`V4_e70`, `V4+V7`, `VerifV5 ep20 EXT1 76/76/73`) | **PASS** |
| Frozen `p14` cuts (`ab / co`, `n=103`) | `≤ 1 / 103` each | **`1 / 0`** (`VerifV5 ep10 m_cut_only`, `hits: 61/55/44`, `UI-46: 0/0`); **`3 / 1`** (`hits: 56/58/60`, `UI-46: 0/0`) | **NOT MET** (supplementary `UI-46 = [0, 0]` achieved!) |
| Gate-induced recall loss (`G4b_fixed`) | `≤ 1 pp` | **`0.00 pp`** across all primary runs | **PASS** |
| Processing deadline / drops / late | `≤ 128 ms`, `0` drops | **`119.9–122.2 ms`** (`Opt2a`), **`114.6–118.4 ms`** (`Opt2c`), `0` drops/late *(analytical projections)* | **PASS (projected)** |
| SRAM / Die area target | `3×32 KiB = 2.82 mm²` | `81.3 KB` (`C56`) → `~92.3 KB` (`+VerifV5`, `5.97 KB` free in `M2`) *(analytical)* | **PASS (projected)** |

---

## 5. Archived Reports & Figures in Repository

- [docs/phase1_7b/REPORT.md](../phase1_7b/REPORT.md) — Phase 1.7b complete experimental report.
- [docs/phase1_8/INVESTIGATION.md](INVESTIGATION.md) — Fundamental recognition recovery & literature review.
- [docs/phase1_8/PREFLIGHT.md](PREFLIGHT.md) — Step 0 WAV audit, normalization validation & hardware preflight.
- [docs/phase1_8/STAGE1_REPORT.md](STAGE1_REPORT.md), [STAGE1_V2_REPORT.md](STAGE1_V2_REPORT.md), [STAGE2A_REPORT.md](STAGE2A_REPORT.md), [STAGE2B_REPORT.md](STAGE2B_REPORT.md), [V2_AUDIT_SUMMARY.md](V2_AUDIT_SUMMARY.md).
- Figures in `docs/phase1_8/figures/`: `p18_forensics.png`, `p18_pareto_frontier.png`, `p18_step0_front_norm.png`, `p18_step0_wavs.png`, `p18_s1_v3_compare.png`.

*(Private weights `.pt`, datasets, score archives `.npz`, and credentials are intentionally excluded from Git.)*

---

## 6. Recommended Next Steps (`22.52 h` T4 Quota Remaining)

1. **`VerifV5` on `V7_e75` (`C64_h24`)** — `V7_e75` has non-overfitting `aux36` (`84/75/72` `aux_lse`) AND higher raw recall (`97/91/88 @ FA≤5`).
2. **Distill `0.5*V4_e70 + 0.5*V7_e75` (`FA==0: 92/90/85, W3_max=1.949`)** into one single **`C64_h24`** student using `V6`'s `kd_wake_pos_only: true` + `aux_kd=0.30`.
3. Proceed to INT8 **QAT**, **RTL**, and **P&R** on IHP SG13G2 once the final Stage-1 + verifier operating point is selected.
