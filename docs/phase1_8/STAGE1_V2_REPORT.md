# SENTINEL — Phase 1.8 Stage 1 v2 Report & Next-Phase Launch

**Branch:** `exp/p18-recog-max` (`1c214c5` evaluated; next pipelines committed at `516de75`, **not pushed**)  
**Evaluated Kaggle Job:** `dakshlohchab886/sentinel-18-stage1-v2` (`KernelWorkerStatus.COMPLETE`, `elapsed=1982.64 s` / `33.04 min`)  
**Archive:** `/home/antigravity/sentinel17_baseline/p18_stage1_v2_out/SENTINEL18_V2/p18_stage1_v2_recog_max/`  
**Verification:** All 6 `.pt` sidecars `ALL_SIDECARS_OK: True`; `0/450` curve replay mismatches on `dev_20/40/60`; `meta.json` byte-identical to Stage 1 `E40`; `gpu_parity` max `1.49e-08`; `ckpt_roundtrip_max_diff = 0.0`; `front_frozen = True` (`stats_sha256: db3f4255...`).

---

## 1. Frozen-Protocol Comparison (`continuous` / `G4b_fixed` identical on primary `clean/+20/+10`)

| Model | `iso` (`aux / w≥0 / w≥c`) | `FA==0` (`c`: hits, cuts) | `FA≤1` (`c`: `c/20/10` | `0/-5` | cuts) | `FA≤5` (`c`: `c/20/10`) | `FA≤10` (`c`: `c/20/10`) | `W2_AUC` (`c/20/10`) |
|---|---|---|---|---|---|---|
| `p17_base_e40` | `96 / - / -` | `3.625`: `79/73/69` (`11/24`) | `3.375`: `79/77/69` \| `45/12` \| `11/26` | `2.750`: `79/79/75` | `2.250`: `81/83/78` | — |
| `p17b_exp18_e100` | `87 / - / -` | `5.750`: `43/44/43` (`0/1`) | `2.500`: `71/71/70` \| `62/39` \| `9/8` | `1.625`: `74/74/74` | `0.625`: `76/77/78` | — |
| `S1_e40` ★ | `100 / 96 / 83` | `3.500`: `78/82/78` | **`2.125`: `89/88/87`** \| `76/-` \| `85/84` | `1.500`: `89/91/89` | `1.000`: `90/91/91` | `0.99980/0.99986/0.99971` |
| `S1_e60` | `102 / 95 / 77` | `4.500`: `68/67/69` (`50/41`) | `3.000`: `84/84/83` \| `-` \| `76/73` | `1.500`: `90/92/89` | `1.000`: `91/93/89` | `0.99985/0.99985/0.99956` |
| `V2_e20` | `101 / 93 / 81` | `3.000`: `78/80/72` (`62/62`) | `2.000`: `84/88/81` \| `62/21` \| `83/77` | `1.375`: `86/89/86` | `0.875`: `87/89/87` | `0.99960/0.99930/0.99903` |
| `V2_e40` | `101 / 96 / 76` | `4.125`: `78/71/64` (`64/53`) | `3.125`: `84/82/78` \| `56/16` \| `77/71` | `1.250`: `89/86/86` | `0.250`: `90/91/88` | `0.99982/0.99980/0.99945` |
| **`V2_e60`** | **`102 / 99 / 73`** | `4.750`: `66/63/46` (`50/40`) | `3.375`: `86/83/75` \| `51/17` \| `82/70` | **`1.625`: `94/91/87`** | **`0.750`: `95/92/88`** | **`0.99990/0.99990/0.99957`** |

- **`V2_e60` improved bulk generalization & isolated recognition**: `iso(wake@0) = 99/103`, `W2_AUC = 0.99990`, `FA≤5 = 94/91/87` (`SHORT <350 ms` `8/10`, `350–650 ms` `65/67` clean), `FA≤10 = 95/92/88`.
- **Stage 1 v2 milestone (`≥93/103` @ `FA≤1`): `NOT MET`**. Strict `FA≤1` pushed `V2_e60` to `c = 3.375` (`86/83/75`).
- **Pre-suppression (`pre_supp`) candidate coverage** (un-suppressed raw dispatch, `0` drops/late, `G4b_fixed` == `cont`):
  - **`S1_e40`**: `≥100/103` @ **`c = -1.500`** → **`100 / 102 / 101`** (`W3 = 126/95` cands/h, `burst = 4`).
  - **`V2_e60`**: `≥100/103` @ **`c = -1.750`** → **`102 / 102 / 100`** (`W3 = 154/104` cands/h, `burst = 4`); `≥98/103` @ **`c = -1.500`** → **`102 / 102 / 98`** (`W3 = 110/74` cands/h).
  - Behind latching `Decoder` (`post_supp`): **impossible** to reach `≥98/103` on any `S1` or `V2` epoch (caps `<96/103`).

---

## 2. Root-Cause Forensics (Why `V2_e60` Spiked at `FA≤1` & Why Untrained `aux` Failed)

1. **`spike_weight = 0.20 (thr = 0.0)` crushed positive peaks**: Despite `1.4–1.9%` loss share, `spike_grad_frac` consumed **`8–20%` of total gradient**, pushing train `pkF` down `3.56 → 2.96` (`-0.60`), `score_max` down `10.30 → 8.67` (`-1.63`), and dropping `marvin/ad63d93c_0` (`+10 dB`) by `-5.07` logits (`+2.40 → -2.67`).
2. **Negative outliers (`p18_frag_trace/hardest_events_analysis.json`)**:
   - **Premature mid-word spikes (strong verifier signal!)**: `off/8a90cf67_3` (`W1 #1`, `V2=+3.86`, `-267 ms` before end) and `go/fa52ddf6_4` (`W2 #2`, `V2=+3.32`, `-276 ms` before end) are **NOT** `marvin` when isolated & complete (`off: right/-3.44`; `go: left/-1.89`).
   - **Complete-word lookalikes (unreviewed pending human listening)**: `bird/5fadb538_0` (`+4.05/+5.02` iso), `bird/fa52ddf6_0` (`+3.71/+3.64` iso), `house/fa52ddf6_0` (`+1.48/+1.56` iso).
3. **`aux` Killer Test (`p18_v2_eval/analyzer/aux_killer_test.json`)**:
   - Unmodified streaming `aux_max` / `aux_lse` scored only **`55–59/103` @ `FA≤1`** (`c = 8.4–10.5`, `AUC_W3 = 0.986–0.999`) because `aux` received **zero streaming negative/noise/partial supervision**.
   - **All `9/9`** top streaming spikes had `aux top-1 == marvin` (`margin +0.51..+7.80`), confirming a single-stage model needs streaming-negative supervision on `aux` too, and a decoupled endpoint verifier needs fine `16 ms`-hop Mel tail evidence.

---

## 3. Hardware Check & Next Two Live Kaggle T4 Runs (`dakshlohchab886`, Fresh `30.00 h` Quota)

Both pipelines are committed locally on `exp/p18-recog-max` @ **`516de75`**, audited by `verifier` (`#63` & `#65`), and queued on Kaggle Tesla T4:

| Job | Architecture & Key Changes | SRAM / Timing Projection (`#57`) | Status |
|---|---|---|---|
| **`sentinel-18-verifier-v1`** | **`V_4k_mel24_aux38`** (`4,584` folded params, `24×32` `384 ms` Mel tail + `4×56` `BCWake` emb + `z_wake` + `aux_margin_max` + `35` raw `aux` logits → 4-class `{neg, cut_aborted, cut_continued, full}`). Dispatched on **raw `pre_supp` `S1_e40` candidates (`c ≥ -1.500`, `100/102/101`)**, `ext1` bounded (`max_ext_streak ≤ 1`). | `87,620 B` (`10,100 B` free in `M2`, fits **`3×32 KiB = 2.82 mm²`**); `Opt2a +1V = 121.51 ms`, `Opt2c +1V = 116.50 ms` | **`QUEUED`** |
| **`sentinel-18-stage1-v3`** | Peak-unleashed **`BCWake` (`n_classes=36`, class `35 = __nonword__`)**: `spike_weight=0.0`, `overlap_sir=[-3, 12]`, `speed=[0.95, 1.05]`, streaming-negative `aux` CE + event-level `aux` margin BCE, zero cut/pair losses. | Same `BCWake` trunk (`+56` params, `M2` free `16.6 KB`), fits `3×32 KiB` & `≤128 ms` | **`QUEUED`** |

*(All SRAM/area/timing/power figures remain analytical projections until QAT, RTL, and P&R.)*
