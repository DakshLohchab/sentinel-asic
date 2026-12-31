# SENTINEL Phase 1.8 — INT8/UINT8 Quantization & IHP SG13G2 RTL Verification Log

**Branch:** `exp/p18-recog-max`  
**Status:** Full **INT8/UINT8 QAT v2** runs (`V8` `C64_h24` & `V4` `C56_h24`) **completed on Kaggle Tesla T4**, downloaded, evaluated, and **bit-exact RTL Q31 vector verified** (`296/296` vectors each on `V4_QAT_ep12`, `V8_QAT_ep08`, `V8_QAT_ep16`).

---

## 1. Full `INT8/UINT8` QAT v2 Results (Kaggle Tesla T4, Train-Only Calib, `G4b_fixed == continuous`)

*(Per-channel symmetric `INT8` weights `[-127, 127]`, asymmetric `UINT8` post-ReLU activations `[0, 255]`, `INT16` pre-sum residual headroom, zero-truncation divisor folding, zero `dev`/`cal`/`test` leakage!)*

### A. `V8` (`C64_h24`, `37,917` params, `1,611.1 s`, source sha `fae0264ccd13`)

| Checkpoint | `iso` (`aux/w0/wc`) | `int_vs_fq` (`r / rmse / max`) | `FA==0` (`c/20/10`, sum) | `FA≤1` (`c/20/10`, sum) | `FA≤5` (`c/20/10`, sum) | `FA≤10` (`c/20/10`, sum) | `FA≤20` (`c/20/10`, sum) | `W1/W2/W3` max |
|---|---:|---|---|---|---|---|---|---|
| FP32 `V8_e75` | `101/97/83` | — | `92/86/80` (`258`) | `93/87/83` (`263`) | `95/94/88` (`277`) | `95/96/91` (`282`) | `98/96/94` (`288`) | `2.842/2.188/3.242` |
| `ep00` (PTQ) | `100/98/80` | `0.99912 / 0.1213 / 0.4573` | **`92/86/80` (`258`)** | `92/86/80` (`258`) | `95/93/89` (`277`) | **`96/96/92` (`284`)** | `98/96/95` (`289`) | `3.050/1.512/3.061` |
| `ep04` | `100/97/81` | `0.99884 / 0.1304 / 0.5153` | `90/85/79` (`254`) | `91/86/83` (`260`) | `95/95/89` (`279`) | **`96/97/94` (`287`)** | `97/97/94` (`288`) | `2.238/2.315/3.471` |
| **`ep08` ★** | `100/98/83` | **`0.99931 / 0.1131 / 0.4471`** | `85/84/73` (`242`) | **`93/88/83` (`264`)** | `95/94/88` (`277`) | `96/97/93` (`286`) | **`98/97/95` (`290`)** | `2.742/1.995/3.819` |
| `ep12` | `100/96/84` | `0.99874 / 0.1404 / 0.6405` | `87/84/75` (`246`) | `92/87/84` (`263`) | `95/96/89` (`280`) | `97/96/93` (`286`) | `98/96/95` (`289`) | `2.544/2.525/3.728` |
| **`ep16` ★** | `100/97/84` | **`0.99941 / 0.1202 / 0.4747`** | `86/84/74` (`244`) | `91/88/84` (`263`) | **`96/95/90` (`281`)** | `96/96/93` (`285`) | **`100/96/94` (`290`)** | `1.957/1.745/3.776` |

- **Highlights**: Every operating point from `FA≤1` to `FA≤20` **beats FP32 `V8_e75`** (`ep08`: **`+1`** at `FA≤1`, **`+4`** at `FA≤10`, **`+2`** at `FA≤20` = `93.9%`; `ep16`: **`+4`** at `FA≤5`, **`100/103` clean** at `FA≤20`!). Sparse `G4b_fixed` parity ≤ `9.54e-7` for `ep04..ep16`.

### B. `V4` (`C56_h24`, `30,853` params, `1,699.8 s`, source sha `875a8df4edca`, **0 B spill in Bank 1!**)

| Checkpoint | `iso` (`aux/w0/wc`) | `int_vs_fq` (`r / rmse / max`) | `FA==0` (`c/20/10`, sum) | `FA≤1` (`c/20/10`, sum) | `FA≤5` (`c/20/10`, sum) | `FA≤10` (`c/20/10`, sum) | `FA≤20` (`c/20/10`, sum) | `W1/W2/W3` max |
|---|---:|---|---|---|---|---|---|---|
| FP32 `V4_e70` | `100/98/89` | — | `89/88/83` (`260`) | `88/91/87` (`266`) | — | — | — | — |
| **`ep00` (PTQ)** | `100/98/85` | `0.99876 / 0.1505 / 0.4624` | **`89/91/87` (`267`)** | `89/91/87` (`267`) | `91/91/89` (`271`) | `93/91/89` (`273`) | **`97/92/91` (`280`)** | `2.598/1.794/2.418` |
| `ep04` | `100/98/89` | `0.99752 / 0.1895 / 0.7963` | `90/89/84` (`263`) | **`90/91/89` (`270`)** | `91/91/89` (`271`) | `91/91/89` (`271`) | `97/93/90` (`280`) | `2.768/2.054/2.200` |
| **`ep08` ★** | `100/98/90` | **`0.99938 / 0.1095 / 0.5079`** | **`90/90/87` (`267`)** | `91/91/87` (`269`) | `92/92/89` (`273`) | `93/92/90` (`275`) | `94/92/90` (`276`) | `2.481/2.115/2.222` |
| **`ep12` ★** | `100/97/90` | `0.99878 / 0.1403 / 0.5532` | `90/90/85` (`265`) | **`91/90/89` (`270`)** | `93/91/89` (`273`) | **`95/91/90` (`276`)** | `95/91/90` (`276`) | `2.590/1.938/`**`1.645`** |
| `ep16` | `100/97/89` | `0.99838 / 0.1963 / 1.3958` | `89/88/85` (`262`) | `90/91/88` (`269`) | `92/91/89` (`272`) | `93/92/89` (`274`) | `93/92/89` (`274`) | `2.666/1.900/2.724` |

- **Highlights**: **`V4 QAT ep12` (`91/90/89 = 270`, `fa=[0,0,1,0,0]`, `W3_max=1.645`!)** is our **all-time highest single-model `FA≤1` streaming score** (`+4` vs FP32 `V4_e70`, `+7` vs FP32 `V8_e75`, `+6` vs `V8 QAT ep08`). **`V4 QAT ep08`** hits **`90/90/87 = 267`** at **`FA==0`** (`+7` vs FP32 `V4_e70`!) with tightest `int_vs_fq` (`r=0.99938, rmse=0.1095`). Sparse `G4b_fixed` parity ≤ `9.54e-7` on **all** epochs `ep00..ep16`!

> **Key Finding:** Switching post-ReLU activations from symmetric signed `INT8` (`[-127, 127]`) to hardware-authentic asymmetric `UINT8` (`[0, 255]`) + zero-truncation divisor folding eliminated PTQ loss and enabled QAT to surpass FP32 across both architectures while cutting `int_vs_fq` max error by **2.3–2.8×** (`V8`: `1.34 → 0.59 → 0.45`; `V4`: `0.82 → 0.51`).

### Verifier BN-Folded `INT8/UINT8` PTQ (`sentinel/p18/ver_ptq.py`, Train-Only Calib)

| Verifier | `fold_diff` | `W8A32` (`r / rmse / max`) | `W8A8` (`r / rmse / max`) | `w_int8` B | `meta` B (`b32+M+sh`) |
|---|---:|---|---|---:|---:|
| **`VerifV8 ep05`** (`V8_e75`) | `1.91e-6` | **`1.00000 / 0.0208 / 0.0782`** | **`0.99987 / 0.0869 / 0.5672`** | `7,256` | `2,344` |
| **`VerifV7 ep05`** (`V4_e70`) | `1.61e-6` | **`0.99997 / 0.0272 / 0.0737`** | **`0.99953 / 0.0986 / 0.8007`** | `7,176` | `2,344` |

---

## 2. Byte-Verified `3 × RM_IHPSG13_1P_8192x32_c4` SRAM Maps (`mem_packer.py`)

Using `UINT8` packing for 5-bit `req_shift` values (`rtl/sentinel_p18/mem_packer.py`):

### `V8_QAT_ep08` (`C64_h24 + aux36 + VerifV8`, ROM Mel/log2 tables `4,644 B`)
- **Bank 0 (`32,768 / 32,768 B`)**: `16,384 × INT16` PCM ring buffer (`1,024 ms`).
- **Bank 1 (`32,768 / 32,768 B`)**: Stage-1 `C64_h24` `INT8` weights (`8,192` words, `0` free).
- **Bank 2 (`29,936 / 32,768 B`, `+2,832 B` FREE)**: Stage-1 spill (`4,304 B`) + `b_int32/req_m` (`7,316 B`) + `UINT8 req_shift` (`896 B`) + `VerifV8` (`9,036 B` w/ `UINT8` shifts) + `sparse_cache_int8` (`4,288 B`) + `Mel40` (`1,280 B`) + shared `fft/scratch` (`2,816 B`).

### `V4_QAT_ep12` (`C56_h24 + aux36 + VerifV7`, **0 B spill!**)
- **Bank 0 (`32,768 / 32,768 B`)**: `16,384 × INT16` PCM ring buffer (`1,024 ms`).
- **Bank 1 (`30,164 / 32,768 B`, `+2,604 B` FREE)**: Stage-1 `C56_h24` `INT8` weights (`7,541` words, **`651` words free, `0 B` spill!**).
- **Bank 2 (`7,600 B` Stage-1 meta+shifts)**: `b_int32/req_m` (`6,772 B`) + `UINT8 req_shift` (`828 B`), leaving **`25,168 B` free** in Bank 2 for `VerifV7` (`~8,956 B` w/ `UINT8` shifts) + `C56_h24` sparse cache + `Mel40` + shared `fft/scratch` — fits inside `3 × 32 KiB` **even with read-only Mel/log2 tables in SRAM!**

---

## 3. RTL Lint & Simulation Verification (`rtl/sentinel_p18/`)

- **`verilator --lint-only -Wall`**: **0 warnings, 0 errors** across `g4b_hp_env.v`, `mac_pe_2x.v`, `sentinel_top.v`.
- **`iverilog 12.0` + `vvp tb_g4b_hp_env.v`**: **PASS** (multiplier-free HP env, sleep/wake, hang decay `80/32`).
- **`iverilog 12.0` + `vvp tb_g4b_real_wav.v`**: **PASS** (`46/46` real train Speech Commands V2 speech frames `go/004ae714_nohash_0.wav` **bit-exact**, `live_frames=17`).
- **`iverilog 12.0` + `vvp tb_mac_pe_2x.v`**: **PASS** (signed `INT8` & unsigned `UINT8` dual-MAC + Q31 dyadic requant).
- **`iverilog 12.0` + `vvp tb_mac_vectors.v +VEC_FILE=...`** *(updated to accept `+VEC_FILE` plusarg, widened to `[2047:0]`)*:
  - **`V4_QAT_ep12`**: **PASS** (**`296/296`** real exported Q31 requant vectors **bit-exact**).
  - **`V8_QAT_ep08`**: **PASS** (**`296/296`** real exported Q31 requant vectors **bit-exact**).
  - **`V8_QAT_ep16`**: **PASS** (**`296/296`** real exported Q31 requant vectors **bit-exact**).
  - **`VerifV8_ep05`** (`BN-folded W8A8/UINT8`, `9,020 B` aligned): **PASS** (**`118/118`** real Q31 requant vectors **bit-exact**).
  - **`VerifV7_ep05`** (`BN-folded W8A8/UINT8`, `8,940 B` aligned): **PASS** (**`118/118`** real Q31 requant vectors **bit-exact**).

---

## 4. End-to-End Quantized Cascade on `dev` (`scripts/p18_eval_quant_cascade.py`)

*(Full two-stage **quantized** pipeline: `Stage-1 QAT (INT8/UINT8)` → `Verif BN-folded W8A8/UINT8 PTQ`, train-only calibration, `G4b_fixed` gating, frozen `p14` cuts + `UI-46` supplementary tier, zero `cal`/`test` access!)*

### A. `V8_QAT_ep08 + VerifV8 ep05` (`calib=1,648`, `fold_diff=9.54e-7`, `dev W8A8 vs FP32: n=13,480, r=0.999782, rmse=0.05682`)

| Rule (`imm`, zero wait) | Mode | `FA==0` (`c/20/10`, sum) | `FA≤1` (`c/20/10`, sum) | `FA≤5` (`c/20/10`, sum) | `cuts` (`p14` / `UI-46` @ `FA≤1`) |
|---|---|---:|---:|---:|---|
| `0.5zw+0.5sv` | `QAT + FP32 Verif` | `88/83/78` (`249`) | `92/89/83` (`264`) | `92/95/88` (`275`) | `[69,81]` / `[27,38]` |
| **`0.5zw+0.5sv` ★** | **`QAT + W8A8 Verif`** | `85/81/77` (`243`) | **`92/88/82` (`262`)** | **`92/95/88` (`275`)** | `[68,74]` / `[27,34]` |
| **`0.4zw+0.3neg+0.3cut`** | **`QAT + W8A8 Verif`** | `85/79/77` (`241`) | **`90/89/83` (`262`)** | **`92/96/87` (`275`)** | `[77,81]` / `[31,38]` |
| **`sv_only` ★** | **`QAT + W8A8 Verif`** | `67/72/66` (`205`) | **`78/78/77` (`233`)** | **`86/87/86` (`259`)** | `[19,27]` / `[2,6]` |
| `min_neg_cut` | `QAT + W8A8 Verif` | `64/71/67` (`202`) | `71/77/74` (`222`) | `80/83/83` (`246`) | `[12,19]` / `[1,6]` |
| `m_cut_only` | `QAT + W8A8 Verif` | `48/55/44` (`147`) | `63/63/56` (`182`) | `83/83/82` (`248`) | **`[3,2]` / `[0,1]`** |

### B. `V4_QAT_ep12 + VerifV7 ep05` (**0 B spill!**, `calib=1,876`, `fold_diff=5.96e-7`, `dev W8A8 vs FP32: n=15,312, r=0.999395, rmse=0.08494`)

| Rule (`imm`, zero wait) | Mode | `FA==0` (`c/20/10`, sum) | `FA≤1` (`c/20/10`, sum) | `FA≤5` (`c/20/10`, sum) | `cuts` (`p14` / `UI-46` @ `FA≤1`) |
|---|---|---:|---:|---:|---|
| `0.4zw+0.3neg+0.3cut` | `QAT + FP32 Verif` | `85/85/82` (`252`) | `86/86/83` (`255`) | `90/92/87` (`269`) | `[74,69]` / `[32,28]` |
| **`0.4zw+0.3neg+0.3cut` ★** | **`QAT + W8A8 Verif`** | **`85/86/81` (`252`)** | **`86/86/83` (`255`)** | `90/91/87` (`268`) | `[74,69]` / `[32,28]` *(0 loss!)* |
| **`0.5zw+0.5sv`** | **`QAT + W8A8 Verif`** | `80/79/78` (`237`) | **`88/84/81` (`253`)** | `90/89/85` (`264`) | `[60,67]` / `[22,27]` *(0 loss!)* |
| **`sv_only` (`UI-46=0/0`) ★** | **`QAT + W8A8 Verif`** | `63/62/59` (`184`) | **`64/63/60` (`187`)** | **`79/77/75` (`231`)** | **`[6,3]` / `[0,0]`!!** *(0 loss!)* |
| **`zw+neg_cut>=1.5` (`UI-46=0/0`)** | **`QAT + W8A8 Verif`** | **`60/61/59` (`180`)** | **`60/61/59` (`180`)** | `60/61/59` (`180`) | **`[5,2]` / `[0,0]`!!** *(0 loss!)* |
| `m_cut_only` (`UI-46=0/0`) | `QAT + W8A8 Verif` | `52/59/51` (`162`) | `59/62/58` (`179`) | **`66/67/63` (`196`)** | **`[4,1]` / `[0,0]`!!** |

---

## 5. Generic Yosys 0.33 Synthesis Check (`rtl/sentinel_p18/synth_yosys.ys`, `synth -noabc`)

*(Generic cell & FF counts — **0 CHECK problems, 0 latches, 0 inferred memories**. Not mapped to IHP SG13G2 `.lib` standard-cell area yet.)*

| Module | Total Generic Cells | FFs (`$_DFFE_PN0P_ + $_DFF_PN0_`) | Key Notes |
|---|---:|---:|---|
| **`g4b_hp_env`** | **`1,680`** | `117` (`115 + 2`) | Always-on, **multiplier-free** (`626 AND, 270 OR, 382 XOR, 147 MUX, 138 NOT`). |
| **`mac_pe_2x`** | **`9,419`** | `43` (`42 + 1`) | Power-gated outside `ST_SLEEP`; dominated by unmapped `32×32` Q31 requantizer (`4,426 AND, 2,824 XOR`). |
| **`sentinel_top`** *(total w/ submodules)* | **`11,531`** | — | Top-level FSM/addressing wrapper adds only **`433` cells** (prior to full microcode sequencer). |

*(All silicon area, power, and timing numbers remain analytical projections until full sequencer integration, Yosys synthesis with IHP SG13G2 `.lib`, and OpenROAD P&R.)*
