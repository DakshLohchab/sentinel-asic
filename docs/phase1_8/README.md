# SENTINEL — Phase 1.8 Complete Progress & Results Ledger

**Branch:** `exp/p18-recog-max` (includes `exp/p17b-kaggle` → `exp/p18-recog-first` → `exp/p18-recog-max`)  
**Target:** IHP SG13G2 `130 nm`, **MARVIN** wake-word ASIC (Direction A), **frozen `p14` + `match14 [-128,+512] ms` + `G4b_fixed`**  
**Kaggle Account:** `dakshlohchab886` (prior to `V9`/`VerifV8`: `31,951.4 s` / `108,000 s`; post-run estimate `~35,725 s` → **`~20.08 h` remaining**, resets `2027-01-02T00:00Z`)  
**Active GPU Runs:** **None** (all jobs completed & downloaded cleanly)  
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
| **P1.8 S1 v8 `C64` (`FA==0`)** ★ | **`V8_e75`** (`37.9k` p) | `92 / 86 / 80` | `258` | `[0,0,0,0,0]` (`c=3.250`) | — | — | **`101 / 97 / 83`** |
| **P1.8 S1 v8 `C64` (`FA≤1`)** ★ | **`V8_e75`** (`37.9k` p) | **`93 / 87 / 83`** | `263` | **`[0,0,0,0,1]`** (`c=3.000`) | `86 / 79` | — | **`101 / 97 / 83`** |
| **P1.8 S1 v8 `C64` (`FA≤5`)** ★ | **`V8_e75`** (`37.9k` p) | **`95 / 94 / 88`** | **`277`** | `[0,0,1,1,5]` (`c=1.875`) | — | — | **Single-model `FA≤5` record!** |
| **P1.8 S1 v8 `C64` (`FA≤10`)** ★ | **`V8_e75`** (`37.9k` p) | **`95 / 96 / 91`** | **`282`** | `[0,0,1,2,9]` (`c=1.125`) | — | — | **Single-model `FA≤10` record!** |
| **P1.8 S1 v8 `C64` (`FA≤20`)** ★ | **`V8_e75`** (`37.9k` p) | **`98 / 96 / 94`** | **`288`** | `[0,0,1,4,19]` (`c=0.625`) | — | — | **All-time `FA≤20` record (`93.2%`)!** |
| P1.8 S1 v9 BA-Gen2 (`FA≤1`) | `V9_e60` (`37.9k` p) | `91 / 88 / 87` | `266` | `[0,0,0,1,1]` (`c=2.875`) | `88 / 84` | — | `100 / 97 / 83` |
| P1.8 S1 v9 BA-Gen2 (`FA≤1`) | `V9_e75` (`37.9k` p) | `90 / 89 / 87` | `266` | `[0,0,1,1,1]` (`c=2.750`) | `87 / 81` | — | `100 / 97 / 85` |
| **2-Model Ens (`FA≤5`)** ★ | **`0.5*V8 + 0.5*V9_e75`** | **`98 / 94 / 89`** | `281` | **`[0,0,1,2,3]`** (`c=1.250`) | — | — | **First `98/103` clean @ `W3_FA=3`!** |
| **2-Model Ens (`FA≤20`)** ★ | **`0.5*V8 + 0.5*V9_e75`** | **`99 / 96 / 93`** | **`288`** | `[0,0,2,7,17]` (`c=0.125`) | — | — | **`99/103` (`96.1%`) clean!** |
| **3-Model Ens (`FA≤1`)** ★ | **`⅓(V4+V7+V8)`** | **`95 / 90 / 87`** | **`272`** | `[0,0,1,0,1]` (`c=2.250`) | — | — | **All-time `FA≤1` ensemble record!** |
| **3-Model Ens (`FA≤10`)** | `⅓(V4+V8+V9_e75)` | **`99 / 94 / 91`** | `284` | `[0,0,1,5,8]` (`c=0.500`) | — | — | — |
| **4-Model Ens (`FA==0`)** ★ | **`¼(V4+V7+V8+V9_e60)`** | **`92 / 90 / 86`** | **`268`** | **`[0,0,0,0,0]`** (`c=2.750`) | — | — | **All-time `FA==0` record!** |
| **4-Model Ens (`FA≤10`)** ★ | **`¼(V3+V4+V7+V8)`** | **`98 / 95 / 93`** | **`286`** | `[0,0,2,4,9]` (`c=0.375`) | — | — | **All-time `FA≤10` ensemble record!** |
| `V3_e60 + VER3` (bal) | `ver_e05` `imm` | `78 / 82 / 76` | `236` | `[0,0,0,1,1]` | `21 / 27` | `1 / 13` | — |
| `V3_e60 + VER4` (ep15) | `0.5z+0.5m_neg, cut≥0.0` | `73 / 75 / 71` | `219` | `[0,0,0,0,0]` (`@3.50`) | `14 / 21` | `1 / 10` | *(ep30–60 overfit)* |
| `V3_e60 + VerifV6` (reg) | `ep25` `EXT1` | `70 / 67 / 67` | `204` | `≤1` | `7 / 12` | `0 / 6` | *(weaker `aux36` proposer vs V4)* |
| `V4_e70 + VerifV5` (`FA≤1`, `EXT1`) | `ep20` `0.5z+0.5sv` | `79 / 78 / 75` | `232` | `[0,0,0,0,1]` (`@1.25`) | `30 / 41` | `7 / 17` | *(overfitting cured)* |
| `V4_e70 + VerifV5` (`cuts≤1`, `imm`) | `ep10` `m_cut_only` | `61 / 55 / 44` | `160` | `[0,0,0,1,0]` (`@2.50`) | **`1 / 0`** | **`0 / 0`** | — |
| `V4_e70 + VerifV7` (`FA==0`, `imm`) | `ep05` `0.4z+0.3neg+0.3cut` | `85 / 85 / 82` | `252` | `[0,0,0,0,0]` (`@2.00`) | `67 / 63` | `28 / 29` | — |
| **`V4_e70 + VerifV7` (`UI-46=0/0`, `EXT1`)** ★ | `ep05` `sv_only` | **`66 / 64 / 65`** | **`195`** | `[0,0,0,1,1]` (`@0.75`) | `6 / 3` | **`0 / 0`!!** | **Best strict `UI-46=[0,0]` (`+27` vs `exp18`)!** |
| **`V4_e70 + VerifV7` (`UI-46=0/0`, `imm`)** ★ | `ep05` `z+neg,cut≥1.5` | **`62 / 61 / 57`** | `180` | `[0,0,0,0,0]` (`@2.00`) | `4 / 2` | **`0 / 0`!!** | **Best zero-wait `FA==0, UI-46=0/0`!** |
| **`V4_e70 + VerifV7` (`cuts=3/1`, `imm`)** ★ | `ep15` `m_cut_only` | **`59 / 59 / 50`** | `168` | `[0,0,0,0,0]` (`@2.50`) | **`3 / 1`** | **`0 / 0`!!** | — |
| **`V8_e75 + VerifV8` (`FA==0`, `imm`)** ★ | `ep05` `0.4z+0.3neg+0.3cut` | **`89 / 88 / 78`** | **`255`** | **`[0,0,0,0,0]`** (`@1.75`) | `66 / 69` | `25 / 32` | **All-time zero-wait verifier `FA==0` (`+125` vs `exp18`)!** |
| **`V8_e75 + VerifV8` (`FA≤1`, `imm`)** ★ | `ep05` `0.5z+0.5sv` | **`92 / 90 / 83`** | **`265`** | **`[0,0,1,1,1]`** (`@0.75`) | `68 / 78` | `27 / 35` | **All-time verifier `FA≤1` (`+53` vs `exp18`)!** |
| **`V8_e75 + VerifV8` (`FA≤1`, `imm`)** ★ | `ep15` `0.5z+0.5sv` | `90 / 86 / 79` | `255` | `[0,0,1,1,1]` (`@1.00`) | `62 / 65` | `22 / 28` | — |
| **`V8_e75 + VerifV8` (`FA≤5`, `imm`)** ★ | `ep05` `0.5z+0.5sv` | **`93 / 94 / 86`** | **`273`** | `[0,0,1,2,5]` (`@0.25`) | `81 / 88` | `34 / 39` | — |
| **`V8_e75 + VerifV8` (`FA≤1`, `imm`)** ★ | `ep05` `sv_only` | **`76 / 79 / 76`** | **`231`** | `[0,0,1,1,1]` (`@-0.25`) | `16 / 28` | `2 / 7` | **`+33` hits vs `VerifV7` `sv_only`!** |
| **`V8_e75 + VerifV8` (`FA≤1`, `imm`)** ★ | `ep05` `min(neg,cut)` | **`74 / 77 / 76`** | **`227`** | `[0,0,1,1,0]` (`@0.25`) | `9 / 21` | `0 / 6` | **`UI-46_ab = 0` @ `227` hits!** |
| **`V8_e75 + VerifV8` (`UI-46=0/0`, `imm`)** | `ep05` `z+neg,cut≥1.5` | `59 / 61 / 52` | `172` | `[0,0,1,1,0]` (`@-1.00`) | **`3 / 1`** | **`0 / 0`!!** | — |
| **`V8_e75 + VerifV8` (`cuts=2/0`, `imm`)** | `ep05` `m_cut_only` | `55 / 53 / 47` | `155` | `[0,0,0,1,0]` (`@1.75`) | **`2 / 0`** | **`0 / 0`!!** | — |

---

## 2. Key Scientific Findings

1. **Best Single-Model Proposer (`V8_e75`, `C64_h24`, `37,917` p)**: 1-gen heterogeneous positive-only KD (`V4_e70 + V7_e75 → C64_h24`) outperforms 2-gen Born-Again KD (`V9`) on tail sharpness (`W3_max: 3.242` vs `3.914`, `W2_max: 2.188` vs `3.319`), `FA≤5` (`277` vs `269`), `FA≤10` (`282` vs `277`), `FA≤20` (**`98/96/94 = 288`** vs `281`), and raw proposer ticks at `@0.00` (`100/99/98`, `W1=4, W2=11, W3=34`).
2. **Gen-2 Born-Again KD (`V9 = V4_e70 + V8_e75 → C64_h24`, `2,171.5 s`)**: lifted `FA≤1` worst-case (`83 → 87` at `e60/e75`, `91/88/87` & `90/89/87`) and provides strong ensemble diversity (`0.5*V8+0.5*V9_e75`: **`98/94/89 @ W3_FA=3`**, **`99/96/93 @ FA≤20`**; `¼(V4+V7+V8+V9_e60)`: **`92/90/86 @ FA==0`**), but amplifies tail variance as a standalone model.
3. **Best Verifier Pairs (`VerifV8` vs `VerifV7`)**:
   - **Recognition / balanced winner**: **`V8_e75 + VerifV8` (`ep05`, `imm`, zero wait)** — `FA≤1`: **`92/90/83` (`265`)**, `FA==0`: **`89/88/78` (`255`)**, `sv_only`: **`76/79/76` (`231`)**, `min(neg,cut)`: **`74/77/76` (`227`, `UI-46_ab=0`)**.
   - **Strict cut-rejection winner**: **`V4_e70 + VerifV7` (`ep05`)** — `EXT1 UI-46=[0,0]`: **`66/64/65` (`195`, `cuts=[6,3]`)**, `imm FA==0 UI-46=[0,0]`: **`62/61/57` (`180`, `cuts=[4,2]`)**.
4. **Hard Limits Identified**: the remaining gap to `≥98/103` at `FA≤1` with frozen `p14` cuts `≤1/103` is **not** model capacity or missing verifier tuning — it is driven by ring-edge `980–990 ms` quiet clips (`5b32733e`, `8a90cf67`), `850 ms` overlap (`6a27a9bf`), ultra-short/clipped utterances, confusable `W3` words (`bird/5fadb538_0`, `house/fa52ddf6_0`, `seven/538e1856_0`), and the perceptual overlap of `p14`'s `100–250 ms` tail cuts (`UI-46` removes faint-tail ambiguities while keeping frozen `p14` intact).

---

## 3. Read-Only CPU INT8 PTQ-Readiness Check (`scratch/ptq_diag_{v3,v4,v8}.json`)

| Model | Variant | `iso` (`aux/w0/wc`) | Hits (`c/10`) | Pearson `r` (`c/10/W3`) | `RMSE` (`c/10`) | `W3_max` | `FA` (`c/f`) |
|---|---|---:|---:|---|---|---:|---|
| `V3_e60` (`c=2.50`) | `W8A32_unrolled` | `100/97/87` | `92 / 86` | `0.99996 / 0.99994 / 0.99978` | `0.0259 / 0.0266` | `4.847` | `2 / 2` |
| `V3_e60` | `W8A8_p9999_unrolled` | `100/97/87` | `91 / 88` | `0.99701 / 0.99583 / 0.98268` | `0.1820 / 0.1970` | `4.231` | `3 / 3` |
| `V4_e70` (`c=2.25`) | `W8A32_unrolled` | `100/98/89` | `88 / 87` | `0.99995 / 0.99992 / 0.99966` | `0.0450 / 0.0622` | `2.324` | `1 / 1` |
| `V4_e70` | `W8A8_maxabs_unrolled` | `99/97/88` | `88 / 87` | `0.99835 / 0.99117 / 0.96088` | `0.1366 / 0.2863` | `2.158` | **`0 / 0`** |
| **`V8_e75` (`c=3.00`)** | `W8A32_unrolled` | `100/97/83` | **`93 / 83`** | `0.99997 / 0.99996 / 0.99980` | `0.0179 / 0.0198` | `3.171` | **`1 / 1`** |
| **`V8_e75`** | `W8A8_p9999_unrolled` | `100/97/81` | **`93 / 81`** | `0.99830 / 0.99779 / 0.99148` | `0.2136 / 0.1416` | `3.118` | `2 / 2` |

*(Train-only calibration, zero QAT, symmetric signed on ReLU — `UINT8` post-ReLU + QAT expected tighter.)*

---

## 4. Analytical ASIC Hardware Budget (`C64_h24 + VerifV8`, IHP SG13G2 `3 × 32 KiB = 98,304 B`)

*(All SRAM/cycle/area numbers are **analytical projections** until QAT, RTL, and P&R.)*

- **`C64_h24` (`estimate_p18`)**: `37,917` training / `35,577` deployed params, `364,896` cold MACs, `67,072` warm MACs, `86,877 B` INT8 total (incl. `672 B` unrolled SSN `f_dw`).
- **`VerifV8` (`mf40, c=32, emb_dim=64`)**: `7,492` params, **`51,480` MACs** (`dw1+pw1+dw2+pw2+pw3+emb_proj+aux_proj+fc1+fc2`), `7,256 B` W8, `1,188 B` B32+scale, peak activation `608 B` (reuses idle `fft_complex + intermediate` scratch).
- **Worst-case `cold + VerifV8` latency (`128.00 ms` limit)**:
  - `Opt2a` (`2-MAC @ 10 MHz`): **`120.69 ms`** (`7.31 ms` slack), warm **`20.86 ms`**.
  - `Opt2c` (`1-MAC @ 12 MHz`): **`119.46 ms`** (`8.54 ms` slack), warm **`22.87 ms`**.
- **Combined SRAM**: `86,877` (`C64_h24`) + `2,520` (`aux36`) + `7,256` (`VerifV8` W8) + `1,188` (`VerifV8` B32+scale) + `1,280` (`Mel40` INT8) = **`99,121 B`** (`-817 B` if read-only tables stay in SRAM). Placing read-only `tables_mel_log2_norm` (`4,644 B`) in ROM/LUT drops SRAM to **`94,477 B` (`+3,827 B` free inside `3 × 32 KiB`)**! Alternatively, `C56_h24 + VerifV7` fits inside `3 × 32 KiB` even with tables in SRAM.

---

## 5. Acceptance Criteria Status (No Criteria Changed)

| Criterion | Frozen Target | Best Current Result | Status |
|---|---|---|---|
| Complete-word recall (`c/20/10`) | `≥ 98 / 103` each | **`93 / 87 / 83`** (`V8_e75` `FA≤1`); **`98 / 96 / 94`** (`V8_e75` `FA≤20`); **`92 / 90 / 83`** (`VerifV8 ep05 imm FA≤1`); **`66 / 64 / 65`** (`VerifV7 EXT1 UI-46=0/0`) | **NOT MET** (gap `5/11/15` pure single-model at `FA≤1`) |
| False alarms (`sil/W0/W1/W2/W3`) | `≤ 1 / h` each | **`[0, 0, 0, 0, 0]`** (`V4_e70`, `V8_e75`, `¼(V4+V7+V8+V9)`, `VerifV8 ep05 imm 89/88/78`) | **PASS** |
| Frozen `p14` cuts (`ab / co`, `n=103`) | `≤ 1 / 103` each | **`1 / 0`** (`VerifV5 ep10`, `hits: 61/55/44`, `UI-46: 0/0`); **`2 / 0`** (`VerifV8 ep05`, `55/53/47`, `UI-46: 0/0`); **`3 / 1`** (`VerifV7 ep15`, `59/59/50`, `UI-46: 0/0`) | **NOT MET** (supplementary `UI-46 = [0, 0]` achieved!) |
| Gate-induced recall loss (`G4b_fixed`) | `≤ 1 pp` | **`0.00 pp`** across all primary runs | **PASS** |
| Processing deadline / drops / late | `≤ 128 ms`, `0` drops | `Opt2a`: **`120.69 ms`**, `Opt2c`: **`119.46 ms`** (`cold + VerifV8`, *analytical*) | **PASS (projected)** |
| SRAM / Die area target | `3×32 KiB = 2.82 mm²` | **`94,477 B`** (`+3,827 B` free w/ ROM tables; *analytical*) | **PASS (projected)** |

---

## 7. Completed `INT8/UINT8` QAT v2 & RTL Verification Summary

See full tables and SRAM maps in [`QAT_RTL_REPORT.md`](QAT_RTL_REPORT.md).

- **`V8 QAT v2` (`C64_h24`, `1,611.1 s`, Kaggle T4)**:
  - **`ep08`**: `FA≤1 @ 2.875`: **`93/88/83` (`264`, `+1` vs FP32)** | `FA≤10 @ 0.375`: **`96/97/93` (`286`, `+4`)** | `FA≤20 @ -0.125`: **`98/97/95` (`290`, `+2`)** | `int_vs_fq`: `r=0.99931, rmse=0.1131, max=0.4471`.
  - **`ep16`**: `FA≤5 @ 1.500`: **`96/95/90` (`281`, `+4` vs FP32)** | `FA≤20 @ -0.125`: **`100/96/94` (`290`, `100/103` clean)** | `int_vs_fq`: `r=0.99941, rmse=0.1202, max=0.4747`.
- **`V4 QAT v2` (`C56_h24`, `1,699.8 s`, Kaggle T4, **0 B spill in Bank 1!**)**:
  - **`ep00` (PTQ)**: `FA==0 @ 2.625`: **`89/91/87` (`267`, `+7` vs FP32)**, `FA≤20 @ 0.000`: **`97/92/91` (`280`)**.
  - **`ep08`**: `FA==0 @ 2.625`: **`90/90/87` (`267`, `+7` vs FP32)** | `FA≤1 @ 2.000`: `91/91/87` (`269`) | `int_vs_fq`: `r=0.99938, rmse=0.1095, max=0.5079`.
  - **`ep12`**: **`FA≤1 @ 2.000: 91/90/89` (`270`, `fa=[0,0,1,0,0]`, `W3_max=1.645` — all-time single-model `FA≤1`!)** | `FA≤10 @ 0.875`: `95/91/90` (`276`).
- **RTL Lint & Simulation (`rtl/sentinel_p18/`)**: `verilator --lint-only -Wall` **0 warnings/errors**; `tb_g4b_hp_env.v` **PASS**; `tb_g4b_real_wav.v` **PASS** (`46/46` real train Speech Commands V2 frames bit-exact); `tb_mac_pe_2x.v` **PASS**; `tb_mac_vectors.v +VEC_FILE=...` **PASS** (**`296/296`** real Q31 requant vectors bit-exact on `V4_QAT_ep12`, `V8_QAT_ep08`, `V8_QAT_ep16`; **`118/118`** on `VerifV8_ep05` and `VerifV7_ep05`).
- **End-to-End Quantized Cascade on `dev` (`scripts/p18_eval_quant_cascade.py`, train-only calib, `G4b_fixed`)**:
  - **`V8_QAT_ep08 + VerifV8 ep05` (`W8A8/UINT8`, `r=0.999782, rmse=0.05682`)**: `0.5zw+0.5sv` `FA≤1`: **`92/88/82` (`262`)**, `FA≤5`: **`92/95/88` (`275`)** | `sv_only` `FA≤1`: **`78/78/77` (`233`, `cuts=[19,27]`, `UI-46=[2,6]`)** | `m_cut_only` `FA==0`: **`48/55/44` (`147`, `cuts=[2,2]`, `UI-46=[0,1]`)**.
  - **`V4_QAT_ep12 + VerifV7 ep05` (**0 B spill!**, `W8A8/UINT8`, `r=0.999395, rmse=0.08494`)**: `0.4zw+0.3neg+0.3cut` `FA==0`: **`85/86/81` (`252`, 0 loss)**, `FA≤1`: **`86/86/83` (`255`, 0 loss)** | `sv_only` `FA≤1`: **`64/63/60` (`187`, `cuts=[6,3]`, `UI-46=[0,0]`, 0 loss!)** | `zw+neg_cut>=1.5` `FA==0`: **`60/61/59` (`180`, `cuts=[5,2]`, `UI-46=[0,0]`, 0 loss!)**.
- **Generic Yosys 0.33 Synthesis (`rtl/sentinel_p18/synth_yosys.ys`, 0 CHECK problems / 0 latches / 0 inferred memories)**: `g4b_hp_env` = **`1,680` cells / `117` FFs** (multiplier-free), `mac_pe_2x` = **`9,419` cells / `43` FFs** (power-gated outside `ST_SLEEP`), `sentinel_top` = **`11,531` cells total** (`433` cells in wrapper skeleton; unmapped generic cells pending IHP SG13G2 `.lib` & OpenROAD P&R).
- **Closed partitions**: `cal` and `test` remain **strictly closed** for single-shot final verification after explicit user sign-off.

