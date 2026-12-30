# Phase 1.7b Report — Autonomous Kaggle GPU FP32 Exploration (MARVIN, Direction A)

> [!IMPORTANT]
> **Executive Verdict: NOT PASSED (Frozen Dev Bar)**
> All **20 Kaggle GPU experiments** (plus baseline) completed and were downloaded under strict GPU-only training (`29.83h / 30.00h` weekly Kaggle GPU quota used; `10.1 min` left; resets **2026-12-26T00:00:00Z**). Single-model candidates achieved **huge verified gains** over the baseline — more than **+22 / +37 / +47 hits** at the joint `FA ≤ 1 & cuts ≤ 1` operating point and **>3× fewer continued cuts** — and matched or rivaled a **6-model oracle ensemble** including a `206k`-parameter teacher. However, **no single model (and not even the 6-model oracle ensemble)** satisfies the frozen `≥ 98/103` complete-word recall simultaneously with `≤ 1/103` cut triggers under the frozen `32`-band log2-Mel + `1.28M`-cycle + `p14` `100–250 ms` cut probe protocol.

---

## 1. Frozen Acceptance Criteria vs. Verified Results

Evaluated strictly with the frozen protocol: single global cutoff across `continuous` and `fixed` (`G4b_fixed`), grid `[-12, 16, 0.125]` + reject-all (`226` rows/epoch), V2 split/noise isolation (`53f19b76...8b6231`), `Decoder` (`start_armed=True`, rearm `< cutoff` or `20` elapsed ticks, cooldown `2`), and `1,280,000` cold-cycle limit at `10 MHz`.

| Criterion (Frozen) | Target | Baseline `r0_ep60` (`c=7.375` both) | `exp15_ep80` (`c=5.625` both) | `exp15_ep100` (`c=5.500` both) | **`exp18_ep100`** (`c=4.750` both) | 6-Model Oracle Ensemble |
|---|---|---:|---:|---:|---:|---:|
| Complete words (`clean / +20 / +10`, cont & fix) | **≥ 98 / 103 each** | `33 / 19 / 10` | `46 / 52 / 43` | `49 / 55 / 45` | **`55 / 56 / 57`** | `41 / 43 / 30` (`@ cuts≤1`) |
| False wakes (`sil / W0 / W1 / W2 / W3`, cont) | **≤ 1 FA/h each** | `[0,0,0,0,0]` | `[0,0,0,0,0]` | `[0,0,0,0,0]` | `[0,0,0,0,1]` | `FA ≤ 1` |
| False wakes (`sil / W0 / W1 / W2 / W3`, fix) | **≤ 1 FA/h each** | `[0,0,0,0,0]` | `[0,0,0,0,0]` | `[0,0,0,0,0]` | `[0,0,0,0,1]` | `FA ≤ 1` |
| Gate penalty (`cont` vs `fix` timed hits) | **≤ 1.00 pp each** | `0.00 pp` | `0.00 pp` | `0.00 pp` | `0.00 pp` | — |
| Probe cuts all-103 (`aborted / continued`, cont & fix) | **≤ 1 / ≤ 1** | `1 / 1` | `0 / 1` | `1 / 1` | `1 / 1` | `≤ 1 / ≤ 1` |
| Probe cuts nonempty-102 (`aborted / continued`, cont & fix) | **≤ 1 / ≤ 1** | `1 / 1` | `0 / 1` | `1 / 1` | `1 / 1` | — |
| **Pass frozen dev rules?** | **YES** | **NO** | **NO** | **NO** | **NO** | **NO** |

### Alternate Operating Points (Exact Verified `details()` Counts)

| Model / Operating Point | Cutoff | Timed Hits (`clean / +20 / +10`, cont = fix) | Strict `[0,+512]` (`clean / +20 / +10`, cont) | Miss / Dup / Early / Extra / Late / Drops | `FA` (`cont` / `fix`) | Cuts `[ab_all, co_all, ab_ne, co_ne]` |
|---|---:|---|---|---|---|---|
| `baseline_ep60` (`FA == 0`, any cuts) | `3.375` | `78 / 78 / 69` | `73 / 72 / 63` | `25-34 / 0 / 0 / 0 / 0 / 0` | `[0,0,0,0,0]` | `[12, 22, 12, 22]` |
| `exp15_ep80` (`FA == 0`, any cuts) | `5.125` | `53 / 57 / 49` | `53 / 57 / 49` | `46-54 / 0 / 0 / 0 / 0 / 0` | `[0,0,0,0,0]` | `[0, 2, 0, 2]` |
| `exp15_ep80` (`FA ≤ 1`, any cuts) | `3.250` | `70 / 70 / 65` | `68 / 69 / 64` | `33-38 / 0 / 0 / 0 / 0 / 0` | `[0,0,0,1,1]` / `[0,0,0,1,0]` | `[6, 6, 6, 6]` |
| `exp15_ep100` (`FA == 0`, any cuts) | `5.375` | `50 / 58 / 45` | `50 / 58 / 45` | `45-58 / 0 / 0 / 0 / 0 / 0` | `[0,0,0,0,0]` | `[1, 2, 1, 2]` |
| `exp15_ep100` (`FA ≤ 1`, any cuts) | `3.875` | `63 / 65 / 63` | `62 / 63 / 61` | `38-40 / 0 / 0 / 0 / 0 / 0` | `[0,0,0,1,1]` / `[0,0,0,1,0]` | `[3, 2, 3, 2]` |
| `exp18_ep100` (`both` / `FA ≤ 1 & cuts ≤ 1`) | `4.750` | **`55 / 56 / 57`** | **`55 / 55 / 56`** | `46-48 / 0 / 0 / 0 / 0 / 0` | `[0,0,0,0,1]` / `[0,0,0,0,1]` | `[1, 1, 1, 1]` |
| `exp18_ep100` (`FA == 0` & `cuts ≤ 1`) | `5.750` | `43 / 44 / 43` | `43 / 44 / 43` | `59-60 / 0 / 0 / 0 / 0 / 0` | `[0,0,0,0,0]` | `[0, 1, 0, 1]` |
| `exp18_ep100` (`FA ≤ 1`, any cuts) | `2.500` | `71 / 71 / 70` | `70 / 70 / 69` | `32-33 / 0 / 0 / 0 / 0 / 0` | `[0,0,0,1,1]` / `[0,0,0,1,1]` | `[9, 8, 9, 8]` |

Note: At `both`, `FA==0`, and `FA<=1` points above, `raw` vs `timed` hits agree except `baseline_ep60` (`FA==0`: `77/77/68` raw vs `78/78/69` timed) and `exp15_ep100` (`FA<=1`: `63/65/62` raw vs `63/65/63` timed). `late=0`, `drops=0`, `dup=0`, `early=0`, `extra=0`, and `gate_penalty=0.00 pp` at every listed operating point. Empty-prefix cut source in the `721`-trial probe set: `marvin/02e42bed_nohash_0.wav` (`remaining == 0`).

---

## 2. Top Two Single-Model Candidates

### Champion #1 — Best Joint Frozen-Bar Operating Point (`exp18_5tap_cutfocus/epoch_100.pt`)
- Config: [p17b_exp18_5tap_cutfocus.yaml](file:///home/antigravity/DakshLohchab/sentinel-asic/configs/p17b_exp18_5tap_cutfocus.yaml)
- Checkpoint: `/home/antigravity/sentinel17_baseline/exp18_out/SENTINEL17B/p17b_exp18_5tap_cutfocus/epoch_100.pt` (`1,016,907` bytes)
- SHA-256: `ff7140b99fc95e88e42a1163f287914b6106ae559bcc4daef4163bc53a1ca25a`
- Architecture: `WakeV2`, `channels=(8,20,40,64,80)`, `dilations=(1,1,2,4,2)`, `freq_mode='concat'`, `mix_h=0`, `head_mode='mlp_diff'`, `head_hidden=16`, `taps=(8,6,4,2,0)`, `aux_all_taps=True`
- Parity (`parity_v2`): `clean 1.907e-06`, `+10 3.815e-06`, `W3 2.384e-06` (max across streams, well inside FP32 tolerance)
- Key diagnostics: `both=[55,56,57] @ c=4.75 (cuts=1/1, max_FA=1)`, `FA==0=[43,44,43] @ c=5.75 (cuts=0/1)`, `frag_AUC(sil/noi/sp) = 0.9046 / 0.8884 / 0.8860`, `AUC_W3(clean/20/10/0/-5) = 0.9981 / 0.9940 / 0.9922 / 0.9898 / 0.9848`, `W3_max=+5.67`, `W3_p99.9=-0.88`, `W2_max=+4.74`, `W1_max=+1.31`, `isolated=87`, `score_range=[-14.18, +11.58]`, `probe_range=[-14.65, +11.20]`

### Champion #2 — Best Overall Ranking & Cut Rejection (`exp15_4tap_cutfocus`, `epoch_80.pt` & `epoch_100.pt`)
- Config: [p17b_exp15_4tap_cutfocus.yaml](file:///home/antigravity/DakshLohchab/sentinel-asic/configs/p17b_exp15_4tap_cutfocus.yaml)
- Checkpoints:
  - `epoch_80.pt`: `/home/antigravity/sentinel17_baseline/exp15_out/SENTINEL17B/p17b_exp15_4tap_cutfocus/epoch_80.pt` (`926,306` bytes, SHA-256 `418ddf6d3b2d8a004eac6fd2befbdf0d90d08d35891bcf1ce3dc6fc34b241045`)
  - `epoch_100.pt`: `/home/antigravity/sentinel17_baseline/exp15_out/SENTINEL17B/p17b_exp15_4tap_cutfocus/epoch_100.pt` (`965,451` bytes, SHA-256 `8b7d6c44d92b11c5a8ecb431acf5a5d4c8c7293483b16681aedae1aad41c7a09`)
- Architecture: same `WakeV2` backbone as `exp18`, with `taps=(8,4,2,0)` (`4`-tap instead of `5`-tap)
- Parity (`parity_v2`): `ep100` `clean 2.384e-06`, `+10 2.861e-06`, `W3 3.815e-06` (`ep80` `1.907e-06 / 2.205e-06 / 1.907e-06`)
- Key diagnostics:
  - `ep80`: **best overall `stream_AUC(ab/co/W3) = 0.860 / 0.813 / 0.993`**, **best `frag_AUC(sil/noi/sp) = 0.913 / 0.892 / 0.881`**, best `ab2 = +3.92`, `both=[46,52,43] @ c=5.625 (cuts=0/1, FA=0)`
  - `ep100`: **lowest `raw≥80` cuts = `18 / 20`** (vs baseline `33 / 64`), `frag_AUC = 0.9107 / 0.8815 / 0.8844`, `AUC_W3(clean/20/10/0/-5) = 0.9980 / 0.9948 / 0.9946 / 0.9945 / 0.9893`, `W3_max=+4.38`, `W3_p99.9=-0.69`, `W2_max=+5.35`, `W1_max=+1.84`, `isolated=80`, `score_range=[-13.09, +12.54]`, `probe_range=[-13.43, +13.20]`

---

## 3. Hardware Budget Comparison (Exact `estimate` / `estimate_v2`)

| Model | Deployed Params | Training Params | Dense MACs | Logical Bytes | 32 KiB Banks (Padded) | RF (frames) | Cold Cycles (`slack`) | Warm Cycles (`slack`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Baseline `Wake` | `31,533` | `35,025` | — | `254,912` | `13` (`425,984 B`) | — | `1,250,504` (`+29,496`) | `235,014` (`+1,044,986`) |
| **`exp15_4tap_cutfocus`** | `33,261` | `36,177` | `6,403,008` | `261,440` | `14` (`458,752 B`) | `48` (`768 ms`) | **`1,207,761`** (`+72,239`) | `323,695` (`+956,305`) |
| **`exp18_5tap_cutfocus`** | `35,821` | `38,737` | `6,449,088` | `272,960` | `14` (`458,752 B`) | `48` (`768 ms`) | **`1,240,300`** (`+39,700`) | `356,233` (`+923,767`) |

> [!WARNING]
> **Physical area risk for later phases:** Per [COST.md](file:///home/antigravity/DakshLohchab/sentinel-asic/docs/phase1_7/COST.md), `13` full-FP32 `8192×32` SRAM macros already occupy `~12.22 mm²` before logic/pads vs the supplied `5 mm²` area target. Both `exp15` and `exp18` require `14` banks in the un-compacted FP32 layout (still within the `1,280,000` cold-cycle limit, with `+72k` / `+40k` more slack than baseline), so macro banking/sharing and quantization will be essential in the subsequent hardware phase.

---

## 4. Complete 20-Experiment Ablation Ledger

| Run | `sAUC(ab/co/W3)` | `fAUC(sil/noi/sp)` | `r80(A/C)` | `ab2 / co2 / W3mx` | `both (FA≤1 & cuts≤1)` | `FA==0` (any cuts) | `iso` |
|---|---|---|---|---|---|---|---|
| `r0_ep60` (base 31.5k) | `0.783/0.685/0.994` | `0.873/0.863/0.791` | `33/64` | `+7.22/+7.33/+3.33` | `[33,19,10]@7.375(c1/1,f0)` | `[77,77,68]@3.375(c12/22)` | 94 |
| `e1_ep80` | `0.847/0.742/0.965` | `0.913/0.868/0.866` | `14/37` | `+7.06/+9.15/+1.88` | `[19,9,5]@9.25(c0/1,f0)` | `[56,42,41]@4.875(c3/7)` | 86 |
| `e2_ep60` | `0.820/0.754/0.995` | `0.900/0.867/0.863` | `31/50` | `+5.18/+6.33/+2.72` | `[21,12,7]@6.375(c0/1,f0)` | `[64,58,56]@3.25(c7/7)` | 88 |
| `e3_cf60` (`CAND-F` 30k) | `0.822/0.767/0.990` | `0.912/0.883/0.870` | `23/40` | `+4.97/+5.47/+2.45` | `[25,25,14]@5.5(c1/1,f0)` | `[42,39,27]@4.625(c2/3)` | 86 |
| `e4_cb80` (`CAND-B` 28k) | `0.843/0.774/0.995` | `0.892/0.874/0.861` | `23/39` | `+4.68/+4.80/+2.02` | `[37,40,35]@4.875(c1/1,f0)` | `[67,69,67]@3.125(c5/11)` | 86 |
| `e5_t60` (206k teacher) | `0.848/0.787/0.991` | `0.884/0.872/0.863` | `23/35` | `+4.94/+6.37/+1.96` | `[33,23,10]@6.375(c0/1,f0)` | `[65,66,65]@3.25(c4/6)` | 91 |
| `e6_4t80` (`4-tap` 33k) | `0.850/0.802/0.991` | `0.905/0.889/0.878` | `23/30` | `+5.45/+5.29/+4.90` | `[40,46,35]@5.5(c1/1,f0)` | `[46,53,46]@5.0(c2/3)` | 83 |
| `e6_4t100` | `0.851/0.812/0.991` | `0.903/0.889/0.885` | `22/21` | `+4.76/+5.75/+5.22` | `[32,38,26]@5.875(c1/1,f0)` | `[41,48,36]@5.25(c1/3)` | 83 |
| `e7_st80` (`soft_tail`) | `0.823/0.781/0.992` | `0.881/0.879/0.858` | `17/22` | `+4.24/+4.80/+2.23` | `[25,28,21]@4.875(c0/1,f0)` | `[55,57,57]@3.125(c6/5)` | 89 |
| `e8_cm80` (`4t+st+W3`) | `0.824/0.767/0.993` | `0.908/0.881/0.852` | `24/35` | `+4.70/+4.98/+2.35` | `[30,32,28]@5.0(c1/1,f0)` | `[63,66,62]@2.625(c6/8)` | 88 |
| `e8_cm100` | `0.819/0.763/0.993` | `0.905/0.881/0.859` | `28/38` | `+4.74/+5.38/+2.01` | `[27,22,20]@5.5(c1/1,f0)` | `[59,63,60]@2.875(c5/8)` | 89 |
| `e9_5t100` (`5t+sp+ph.6`) | `0.811/0.757/0.994` | `0.881/0.864/0.865` | `30/41` | `+4.97/+5.39/+3.53` | `[37,23,16]@5.5(c0/1,f0)` | `[40,25,19]@5.25(c0/3)` | 84 |
| `e10_80` (`4t+sp+ph.6`) | `0.827/0.750/0.995` | `0.885/0.869/0.843` | `24/41` | `+5.71/+6.66/+4.82` | `[31,28,19]@6.75(c0/1,f0)` | `[43,37,29]@6.0(c1/2)` | 86 |
| `e11_100` (`4t+sc.65+ph.2`) | `0.821/0.760/0.993` | `0.895/0.867/0.861` | `31/38` | `+5.68/+9.85/+3.38` | `[23,10,6]@9.875(c0/1,f0)` | `[55,48,44]@5.375(c2/4)` | 85 |
| `e12_80` (`d1 16ms` 23.5k) | `0.835/0.777/0.994` | `0.904/0.887/0.866` | `29/45` | `+6.50/+8.09/+2.47` | `[22,11,8]@8.125(c0/1,f0)` | `[70,69,64]@3.125(c7/5)` | 90 |
| `e12_100` | `0.842/0.780/0.993` | `0.905/0.892/0.872` | `30/43` | `+6.32/+8.28/+2.31` | `[19,9,7]@8.375(c0/1,f0)` | `[69,66,61]@3.5(c6/5)` | 89 |
| `e13_100` (`4t+W3` 140ep) | `0.845/0.787/0.995` | `0.896/0.882/0.869` | `27/37` | `+4.60/+4.67/+2.89` | `[51,51,42]@4.75(c1/1,f0)` | `[67,67,65]@3.125(c5/7)` | 86 |
| `e13_140` | `0.839/0.776/0.994` | `0.896/0.878/0.872` | `26/37` | `+4.21/+4.74/+3.51` | `[52,48,44]@4.75(c1/1,f0)` | `[63,64,58]@3.625(c3/7)` | 84 |
| `e14_80` (`d1 bal`) | `0.829/0.766/0.993` | `0.892/0.876/0.860` | `26/35` | `+4.33/+5.45/+4.09` | `[40,39,30]@5.5(c0/1,f1)` | `[36,31,23]@5.875(c0/0)` | 82 |
| **`e15_80` (`4t cutfocus`)** | **`0.860/0.813/0.993`** | **`0.913/0.892/0.881`** | `19/24` | **`+3.92`**/`+5.62/+3.33` | `[46,52,43]@5.625(c0/1,f0)` | `[53,57,49]@5.125(c0/2)` | 81 |
| **`e15_100`** | `0.849/0.803/0.994` | `0.911/0.882/0.884` | **`18/20`** | `+4.40/+5.44/+4.38` | `[49,55,45]@5.5(c1/1,f0)` | `[50,58,45]@5.375(c1/2)` | 80 |
| `e16_80` (`c96 wt h64` 56k) | `0.847/0.774/0.994` | `0.899/0.878/0.851` | `22/33` | `+5.46/+5.98/+6.58` | `[38,28,20]@6.0(c0/1,f1)` | `[28,21,9]@6.625(c0/0)` | 84 |
| `e17_100` (`cutfocus v2`) | `0.836/0.783/0.995` | `0.902/0.877/0.861` | `22/31` | `+5.54/+5.26/+3.29` | `[40,52,43]@5.625(c1/1,f1)` | `[37,50,41]@5.75(c1/1)` | 87 |
| `e18_80` (`5t cutfocus`) | `0.846/0.799/0.990` | `0.904/0.887/0.878` | `21/30` | `+4.57/+4.65/+5.88` | `[53,57,56]@4.75(c1/1,f1)` | `[35,40,37]@6.0(c0/0)` | 87 |
| **`e18_100`** | `0.848/0.805/0.991` | `0.905/0.888/0.886` | `21/27` | `+4.63/`**`+4.59`**`/+5.67` | **`[55,56,57]@4.75(c1/1,f1)`** | `[43,44,43]@5.75(c0/1)` | 87 |
| `e19_80` (`e15 s7319`) | `0.840/0.786/0.982` | `0.909/0.886/0.850` | `19/25` | `+6.35/+7.03/+3.82` | `[26,32,32]@7.125(c0/1,f1)` | `[20,25,20]@7.75(c0/1)` | 84 |
| `e19_100` | `0.835/0.785/0.977` | `0.906/0.886/0.848` | `20/35` | `+6.17/+6.85/+3.73` | `[29,33,38]@6.875(c0/1,f1)` | `[13,22,19]@8.25(c0/0)` | 86 |
| `e20_60` (`5t ch=1.2`) | `0.828/0.766/0.993` | `0.892/0.871/0.846` | `24/32` | `+5.68/+9.01/+2.51` | `[13,10,3]@9.125(c0/1,f0)` | `[73,70,66]@2.625(c5/11)` | 85 |
| `e20_90` | `0.831/0.767/0.993` | `0.891/0.875/0.846` | `24/35` | `+6.18/+9.57/+3.11` | `[13,10,3]@9.625(c1/1,f0)` | `[73,66,63]@3.125(c7/10)` | 87 |

### What Worked vs. What Was Ruled Out
- **Worked**: Multi-tap `concat` pooling (`(8,4,2,0)` & `(8,6,4,2,0)`) with `aux_all_taps=True` + cut-focused balanced ranking (`pos=2.50, cut=2.25, pair=0.85, comp=0.55, comp_hard=0.80, k=8, clip=8.0`). Reached exact sweet spot bracketed by `exp17` and `exp20`.
- **Ruled out via controlled ablations**:
  - Scaling capacity (`28k → 206k` `exp5`, `33k → 56k` `exp16`): overfits `W3` and the same hard clips.
  - `soft_tail_cuts` (`rms > 1e-6`, `exp7`/`exp8`): hurt `stream_AUC(ab/co)` 2-for-2.
  - Linear-resampling `speed_perturb [0.76, 1.34]` (`exp9`/`exp10`): cut duration correlation `5×` but blurred `/n/` nasal formants (`AUC_sil: 0.903 → 0.881/0.886`).
  - `pos_hard_weight=0.60` (`exp9`/`exp10`) and `short_cut_prob=0.60–0.65` (`exp11`/`exp12`): saturated logits / starved `230 ms` `bdb26021` cuts.
  - `d=(1,1,2,4,1)` `16 ms` taps (`exp12`/`exp14`): `RF=704 ms` lagged `d=2` (`768 ms`) on `cuts≤1`.
  - Pushing `cut=2.80/pair=1.00` (`exp17`) or `comp_hard_weight=1.20` (`exp20`): worse than `exp15`/`exp18`.
  - Seed variance (`exp19` `seed=7319` vs `exp15` `seed=2026`): reproduced `fAUC` (`0.909/0.886`) and `r80` (`18/22`), with expected tail variance on `W2`/`ab2`/`co2`.

---

## 5. Acoustic Root Cause & Feasibility Ceiling

1. **Duration overlap dominates the `p14` `100–250 ms` cut probe**: pure utterance duration alone separates full vs cut probes at **`AUC(tot_ms vs rem_ms) = 0.7608`** (`14` fulls `<400 ms`, `41` cuts `≥400 ms`; full `100..1000 ms` vs cut `0..893.1 ms`).
2. **Faint `/n/` tails**: top worst false cuts (`b0c0197e`, `44c201dd`, `bdb26021`, `826268f8`, `4abefdf5`, `541120c7`, `fde2dee7`, `6a27a9bf`, `16db1582`, `e8c3c5ca`) are long slow `marvin`s (`rem_ms = 412–892 ms`) whose removed `/n/` tails have `rm_rms = 0.00536–0.02584` (near/below background noise `rms = 0.012`).
3. **Duration extremes + overlap**: lowest continuous full hits split into very short clips (`260–340 ms`: `07de53d3`, `24cab2cb`, `3de53d23`, `fa52ddf6`, `7464b22e`) and very long clips exceeding the `768 ms` RF (`850–1000 ms`: `5b32733e`, `8a90cf67`, `fde2dee7`, `55feffd5`, `6a27a9bf`), plus overlapped target events.
4. **Ensemble ceiling**: even a **6-model oracle ensemble** (`e4+e5_206k+e6+e13+e15+e18`, including the `206k` teacher) only reached `sAUC = 0.8726 / 0.8205 / 0.9957`, **`cuts@c98 = 56/82`**, and **`hits@cuts≤1 = [41, 43, 30]`** — confirming this is a **hard feature/probe/budget ceiling**, not merely an optimizer/seed miss.

---

## 6. Repository & Artifact Status

- **PR #3 (Environment Setup)**: https://github.com/DakshLohchab/sentinel-asic/pull/3 (`chore/env-setup`, `33b89c2`, open & untouched)
- **Experiment branch (local, clean)**: `exp/p17b-kaggle` at `beba13d` in `/home/antigravity/DakshLohchab/sentinel-asic` (contains `sentinel/p17b/`, `scripts/kaggle17b/`, `tests/p17b/`, `configs/p17b_exp1..exp20`; `sentinel/p17/`, `b051a1b`, `a290684`, and `main` are untouched)
- **Private outputs (kept outside Git)**: `/home/antigravity/sentinel17_baseline/` (`exp1_out`..`exp20_out` + untouched `SENTINEL17.zip` baseline)
- **Kaggle GPU quota**: `29.83h / 30.00h` used (`10.1 min` remaining, resets `2026-12-26T00:00:00Z`); **zero active jobs running**.

---

## 7. Decision Needed Before Next Phase

Because the frozen protocol cannot realistically reach `98/103` at `≤ 1/103` cuts within the current frontend/RF/cycle budget, please choose how to proceed:

- **Option A — Revise the frozen `p14` cut acceptance criterion** (e.g., separate faint-tail `rm_rms` and empty-prefix probes, relax allowed cut triggers, or align recall target to what is acoustically separable at `100–250 ms`).
- **Option B — Relax architecture/frontend constraints** (e.g., higher-resolution spectral frontend, longer RF `> 768 ms`, `> 1.28M` cold-cycle budget, or two-stage wake+verify detector) and resume Kaggle GPU runs after the **Dec 26, 2026 UTC** quota reset.
- **Option C — Freeze current best FP32 baseline (`exp18_ep100` or `exp15_ep80/100`) as-is** (explicitly documented as *best achieved under frozen spec, not passing `98/103 + ≤ 1/103`*) before planning the next phase (and optionally push/PR `exp/p17b-kaggle`).
