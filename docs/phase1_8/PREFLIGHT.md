# SENTINEL — Phase 1.8 Preflight & Step 0 Real-Audio Audit

**Branch:** `exp/p18-recog-first` @ commit `14e194b` (branched from `exp/p17b-kaggle` @ `beba13d`; **not pushed**)  
**Status:** CPU implementation & preflight **COMPLETE — STOPPED before GPU training pending your explicit approval.**

> [!IMPORTANT]
> **No GPU training, no Stage 2, no INT8/QAT, no RTL, and no repository push have been performed.**  
> Prior branches (`exp/p17b-kaggle`, `chore/env-setup` / PR #3), `sentinel/p17/`, `sentinel/p17b/`, `p14/fragments.py`, `G4b_fixed`, and all prior checkpoints/score archives are preserved untouched.

---

## 1. Step 0 — Real Speech Commands V2 WAV Acoustic Audit

Official tarball (`speech_commands_v0.02.tar.gz`) verified with exact SHA-256 `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58`. Audit ran exclusively on `train` (`84,843` words, `dude_miaowing`/`exercise_bike`/`white_noise`) and `dev` (`5,398` words, `running_tap`); **`cal` and `test` were never touched.**

> [!NOTE]
> **Headless VM perceptual caveat:** This remote Linux container has no audio output device, so these clips were inspected via raw waveforms, RMS envelopes, `bounds()` vs `-20 dB`-relative energy boundaries, zero-crossing rate, and normalized Mel spectrograms — **not** listened to by ear. Where subjective perceptual ambiguity remains (e.g., faint nasal tails or `b0c0197e`), human listening confirmation is noted rather than assumed.

### Flagged `dev` Recordings (Real WAV Measurements)

| File | `bounds()` (ms) | `-20 dB` alt (ms) | `peak` | `r_sp` | `r_pre` / `r_post` | Est. SNR | Frozen `p14` cut / rem / `rm_rms` | Finding |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `marvin/02e42bed_nohash_0.wav` | `670–750` (`80`) | `660–760` (`100`) | `0.378` | `0.083` | `0.0034` / `0.0000` | `29.1 dB` | `100` / **`0`** / `0.0744` | **Source defect, not `bounds()` error**: ~100 ms clipped burst followed by dead digital zero. Empty prefix in `p14`. |
| `marvin/2c727642_nohash_1.wav` | `450–600` (`150`) | `440–610` (`170`) | `0.608` | `0.157` | `0.0116` / `0.0000` | `25.4 dB` | `129` / `21` / `0.1686` | **Source defect**: ~170 ms abrupt burst ending at digital zero. |
| `marvin/5b32733e_nohash_0.wav` | `0–980` (`980`) | `0–1000` (`1000`) | `0.041` | `0.015` | `nan` / `0.0048` | `10.1 dB` | `159` / `821` / **`0.0091`** | Heavy low-frequency DC/hum drift dominating Mel bands 0–1; removed tail below `0.012` noise bed. |
| `marvin/8a90cf67_nohash_0.wav` | `0–1000` (`1000`) | `0–1000` (`1000`) | `0.836` | `0.269` | `nan` / `nan` | `108.6 dB` | `107` / `893` / `0.1309` | Fills 100% of 1,000 ms window — exceeded old `768 ms` RF by `232 ms`; now fits `1,008 ms` `BCWake` RF. |
| `marvin/b0c0197e_nohash_0.wav` | `250–950` (`700`) | `240–960` (`720`) | **`0.995`** | `0.189` | `0.0094` / `0.0254` | `23.0 dB` | `119` / `581` / `0.0232` | Clear loud `MARVIN` near full-scale clipping with a post-word puff at ~950 ms (`r_post=0.0254`). |
| `marvin/bdb26021_nohash_0.wav` | `90–1000` (`910`) | `80–1000` (`920`) | `0.391` | `0.064` | `0.0025` / `nan` | `28.1 dB` | `231` / `679` / **`0.0054`** | **Smoking gun (`p14` false-cut trigger)**: spoken word ends ~700 ms; tiny click at ~990 ms pulled `bounds()` to `1,000 ms`, so cutting `231 ms` leaves a **complete `MARVIN`**. |
| `marvin/e8c3c5ca_nohash_0.wav` | `290–960` (`670`) | `280–990` (`710`) | `0.335` | `0.055` | `0.0035` / `0.0094` | `21.5 dB` | `196` / `474` / **`0.0067`** | **Smoking gun (`p14` false-cut trigger)**: spoken word ends ~680 ms; tiny click at ~960 ms pulled `bounds()` to `960 ms`, so cutting `196 ms` leaves a **complete `MARVIN`**. |
| `marvin/4abefdf5_nohash_0.wav` | `240–1000` (`760`) | `230–1000` (`770`) | `0.294` | `0.045` | `0.0049` / `nan` | `19.2 dB` | `137` / `623` / **`0.0116`** | Faint tail below `0.012` noise bed (human listening recommended for perceptual completeness). |
| `marvin/541120c7_nohash_0.wav` | `50–720` (`670`) | `40–730` (`690`) | `0.545` | `0.118` | `0.0125` / `0.0062` | `23.9 dB` | `224` / `446` / `0.0486` | Clean representative normal `MARVIN` (clear `/mɑːr/` → `/vɪn/` two-syllable contour). |
| `happy/f34e6f44_nohash_0.wav` | `370–850` (`480`) | `340–870` (`530`) | `0.260` | `0.058` | `0.0046` / `0.0047` | `21.9 dB` | — | **#1 `exp18` `W3` FP (`+5.67`)**: two-syllable envelope similar to `MARVIN`, but has a sharp high-band `/i/` burst (Mel bins 20–31) at 650–850 ms obscured by old `1e-12` crush & pooling. |

### Dataset-Wide Duration Distribution (Real V2)

- **`dev` `MARVIN` (`103` files):**
  - `bounds()` duration: `min=80`, `p10=372`, `med=530`, `p90=886`, `max=1000 ms` (`10/103` `<350 ms`, **`13/103` `≥800 ms`**).
  - `-20 dB`-rel duration: `min=100`, `p10=396`, `med=560`, `p90=928`, `max=1000 ms` (`4/103` `<350 ms`, **`14/103` `≥800 ms`**).
  - Largest `bounds()` vs `-20 dB` gaps: `471a0925` (`620` vs `940 ms`, **`+320 ms`**), `c256377f` (`+150 ms`), `c6389ab0` (`+150 ms`), `2e0d80f7` (`+120 ms`).
  - Frozen `p14` summary: `empty_prefix=1/103`, `faint_tail(rm_rms < 0.012)=8/103` (all preserved unchanged in the frozen benchmark).
- **`train` `MARVIN` (`1,710` files):**
  - `bounds()` duration: `min=80`, `p10=370`, `med=530`, `p90=960`, `max=1000 ms`.
  - **`8` `<150 ms`**, **`110` (`6.4%`) `<350 ms`**, and **`302` (`17.7%`) `≥800 ms`** — nearly 1 in 5 training targets exceeded the old `768 ms` RF!

![Flagged Dev Speech Commands V2 Waveforms and FrontV2 Mel Spectrograms](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/49d73768-aa4a-4177-95a6-3800387c7db1/p18_step0_wavs.png)

---

## 2. Train-Only Normalization Validation (`Front` vs `FrontV2`)

Evaluated exclusively on `512` `DrawP18` **training** streams (`97,792` Mel frames, `seed=2026`): `speech(RMS ≥ 0.04) = 4,660`, `faint(0.002–0.012) = 822`, `ambient = 7,640`, `digital-zero(<1e-6) = 19,393`.

| Frontend Variant | `mean_med` (bits) | `std_med` (bits) | `std` Range | Active `p99−p01` (σ) | Speech − Ambient (σ) | Speech − Zero (σ) | Faint − Zero (σ) | `\|z\| > 4σ` | Active % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Old `Front (1e-12, all frames)`** | `-13.00` | **`13.67`** | `13.35–14.98` | **`1.65 σ`** | **`0.21 σ`** | `2.65 σ` | `2.04 σ` | `0.00%` | `100.0%` |
| `FrontV2 (1e-08, fit_active)` | `-6.33` | `3.43` | `3.07–4.24` | `6.47 σ` | `0.87 σ` | `6.89 σ` | `4.42 σ` | `0.18%` | `80.1%` |
| **`FrontV2 (1e-06, fit_active)`** ✓ | **`-6.28`** | **`3.27`** | **`2.93–3.85`** | **`6.73 σ`** | **`0.90 σ`** | **`5.14 σ`** | **`2.60 σ`** | **`0.28%`** | **`79.9%`** |
| `FrontV2 (1e-05, fit_active)` | `-6.23` | `3.07` | `2.80–3.70` | `6.74 σ` | `0.92 σ` | `4.30 σ` | `1.73 σ` | `0.24%` | `79.6%` |

**Why `1e-6` (`−19.93 bits` / `−60 dBFS`) is selected:**
- Cuts `std` by **`4.18×`** (`13.67 → 3.27` bits) and expands active speech dynamic range by **`4.08×`** (`1.65 → 6.73 σ`).
- Boosts Speech-vs-Ambient separation by **`4.29×`** (`0.21 → 0.90 σ`) with negligible clipping (`0.28%` `|z| > 4σ`).
- Retains stronger faint-tail contrast (`2.60 σ`) than `1e-5` (`1.73 σ`) without `1e-8`'s harsher digital-zero cliff (`6.89 σ` vs `5.14 σ`).

![Train-Only Normalization Comparison](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/49d73768-aa4a-4177-95a6-3800387c7db1/p18_step0_front_norm.png)

---

## 3. Architecture, RF Proof & Verified Hardware Budget (`BCWake C56_h24`)

### Key Tuning Discovery During Preflight
The initial unstrided `BCWake` draft (`24,781` params, `RF=63`) **failed** the serial `128 ms` deadline (`1,822,466` cycles = `182.2 ms`) because `63` frames of FFT (`760k` cycles) left ~`388k` pre-stall cycles for neural work while unstrided `trans_pw` + 2D `f_dw` consumed `857k` neural cycles.

Applying **two classic BC-ResNet / KWS optimizations** resolved both deadline and SRAM packing simultaneously:
1. Causal `stem` stride `(2, 2)` (`32 ms` stem cadence, still `4×` finer than the `128 ms` decision tick).
2. `AvgPool2d((1, f_stride))` immediately before `trans_pw` (`1×1`) so frequency downsampling happens before pointwise mixing (preserving all 16 sub-bands via a shift-add mean in future RTL).

### Final `C56_h24` Specification ([arch.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p18/arch.py), [budget.py](file:///home/antigravity/DakshLohchab/sentinel-asic/sentinel/p18/budget.py))

- **Topology:** `stem(1→8, k=(3,5), s=(2,2))` → `BC(8→16, k=3, d=1, fs=2, sb=4)` → `BC(16→24, k=3, d=2, fs=2, sb=4)` → `BC(24→36, k=3, d=2, fs=1, sb=2)` → `BC(36→56, k=3, d=4, fs=1, sb=2)` → `proj(224→56)` → ordered 4-tap readout `taps=(12, 8, 4, 0)` (`384, 256, 128, 0 ms`) → `wake MLP(224→24→1)` + training-only `aux(56→35)`.
- **No phoneme auxiliary head** (omitted per requirement #6; zero fabricated linear phoneme labels).
- **Exact RF:** `63` Mel frames = **`1,008.0 ms`** (`extra_left = 0`), mathematically and **autograd-Jacobian verified**: tick 1 depends on **all `63` frames `[8..70]`** and **zero** frames outside `[8..70]`.
- **Parameters:** `28,881` deployed (`30,876` training — **19% smaller** than `exp18`'s `35,821`).
- **Dense train MACs (`49,152`-sample stream):** `3,007,012`.

| Metric | `p17` Baseline | `p17b` `exp18` | **Phase 1.8 `BCWake C56_h24`** | Notes |
|---|---:|---:|---:|---|
| Deployed params | `31,533` | `35,821` | **`28,881`** | Clean 35-class `aux` dropped at deploy |
| Receptive field | `48` (`768 ms`) | `48` (`768 ms`) | **`63` (`1,008 ms`)** | Full `16,384`-sample ring, 0 extra PCM SRAM |
| Sparse cache slots | — | — | **`12,496`** | Rows `[32, 128, 128, 96, 144, 224]` |
| FP32 total bytes / 32 KiB banks | `13` (`12.22 mm²`) | `14` (`13.16 mm²`) | **`222,800 B` / `12` (`11.28 mm²`)** | Exact unpacked rule matching `p17/budget.py` |
| **INT8 est. bytes / packed banks** *(projection only)* | — | `~4` (`3.76 mm²`) | **`83,445 B` / `3` (`2.82 mm²`)** | Leaves `~2.18 mm²` for logic+pads in `5 mm²` target; **no PTQ/QAT/RTL verified yet** |
| **Cold cycles (`10 MHz`)** | `~1,220,000` | `1,240,300` | **`1,222,332` (`122.23 ms`)** | **`57,668` cycles (`5.77 ms`) slack** (`≤128 ms`) |
| — Cold breakdown | — | — | `spectral=760,347`, `neural=321,528`, `pcm_gate=19,944`, `xfer=12,928`, `startup=20,000`, `stalls=87,585` | Serial 1 MAC/cyc, 0 overlap credit |
| **Warm cycles (`10 MHz`)** | — | `356,233` | **`194,082` (`19.41 ms`)** | **`1,085,918` cycles (`108.59 ms`) slack** (**45.5% faster** warm!) |
| Est. SRAM BW (`10 MHz`, INT8) | — | — | **`2.39 MB/s` cold / `2.95 MB/s` warm** | Well below single 32-bit port (`40 MB/s` peak) |
| 2-entry queue (`28,118` ticks) | — | — | **`0` drops, `0` late, `0` backlog** | Verified on `always_cold`, `first_cold_then_warm`, `restart_every_11` |

---

## 4. Verification Summary (All CPU-Only, Zero Training)

| Check | Result |
|---|---|
| `ruff check sentinel/p18 scripts/kaggle18 tests/p18` | **PASS** (`All checks passed!`) |
| `pytest -v tests/p18` | **PASS** (`9/9 passed in 25.67s`) |
| `pytest -q tests/p17b` (regression check) | **PASS** (`8/8 passed in 35.41s`) |
| Autograd RF & causality proof | **PASS** (`rf=63`, tick 1 exact support `[8..70]`, 0 future/stale leak) |
| `CacheP18` vs `dense_p18` parity | **PASS** (`max_error < 1e-5` on synthetic bursts + real V2 `clean`, `+10`, `W3`, chunk invariance) |
| `isolated_both_heads` fix caught & verified | **PASS** (fixed `n_pcm` bug: `rf_frames*256` → `(rf_frames+1)*256` = `16,384` samples) |
| Zero digital-zero cliff in `DrawP18` | **PASS** (all non-clean positive tails retain continuous noise bed `tail_rms > 1e-4`) |
| Strict partition & leakage guard | **PASS** (`train` ∩ `dev` files & noise empty; `DrawP18(dev)` raises immediately) |
| `objective_stage1` zero-cut guard | **PASS** (raises if `cut_weight != 0` or `pair_rank_weight != 0`; finite grads verified) |
| Supplementary fragment tiers | **PASS** (reported alongside unchanged frozen `p14`, never overrides pass/fail) |
| Private Kaggle bundle built (NOT pushed) | **PASS** (`/home/antigravity/sentinel17_baseline/kaggle_p18_stage1/sentinel-18-stage1-bcresnet.ipynb`, `51` files, `bundle_sha256: 2bc5f15392a4e82b895e55e9587556f8e1ba3c97de74bddbc52df7f7f50ba6cc`, `is_private: true`, `enable_internet: false`, no `.pt`/`.npz`/`.wav` bundled) |

---

## 5. Expected Contribution & Minimal Future Ablation Strategy

We change 4 tightly coupled root-cause fixes together in Stage 1 to test the combined recognition-first hypothesis within **one** bounded GPU run (`configs/p18_stage1.yaml`). Do **not** launch multiple GPU runs automatically; if Stage 1 misses the `≥85/103` milestone, isolate factors in this order:

| Change | Root Cause Targeted | Expected Role | Single-Factor Ablation (only if Stage 1 falls short) |
|---|---|---|---|
| `FrontV2` (`1e-6` floor + `fit_active`) | RC-1 (`13.7–15.4` bit crush) | `4.1×` active speech dynamic range, `4.3×` speech-ambient separation | Revert to `1e-8` / `1e-5` floor if faint endings or clipping dominate |
| Zero `cut` / `pair_rank` + clean 35-class `aux` | RC-2 (`56.4%` cut loss domination) | Unconflicted `MARVIN` vs `other` decision boundary | Adjust `aux_weight` (`0.35 → 0.15` or `0.6`) or `comp_hard_weight` |
| Continuous noise beds + no `quality()` drop | RC-3 & RC-5 (zero-cliff + dropped long/short `MARVIN`s) | Removes artificial shortcut; covers all `1,710` train `MARVIN`s | Compare keeping vs filtering extreme `<150 ms` broken clips (`8/1,710`) |
| `BCWake C56_h24` (`RF=63`, `SSN`, 4 ordered taps) | RC-4 (`768 ms` truncation) & RC-6 (pooling/ordering) | Covers `302/1,710` long `≥800 ms` `MARVIN`s + `/m-ɑː-v-ɪ-n/` order | Test unstrided-stem / `head_hidden=32` or add true forced-aligned phoneme aux (future separate experiment) |

---

## 6. Bounded Stage 1 GPU Plan & Approval Request

- **Config:** [configs/p18_stage1.yaml](file:///home/antigravity/DakshLohchab/sentinel-asic/configs/p18_stage1.yaml)
  - `60` epochs × `120` steps (`7,200` updates), `batch=64` (`24` pos / `34` comp / `6` amb), `AdamW`, `peak_lr=0.0025`, `warmup=5`, cosine floor `0.04`, `EMA=0.995`, `seed=2026`.
  - **`cut_weight: 0.0`, `pair_rank_weight: 0.0`**, `pos_weight: 1.5`, `comp_weight: 1.0`, `comp_hard_weight: 0.6`, `full_neg_weight: 0.5`, `amb_weight: 0.25`, `aux_weight: 0.35`.
  - Checkpoints saved every `10` epochs (`10, 20, 30, 40, 50, 60`); full dev reviews (deployed `wake` head + `aux` head reported separately, recall-vs-FA curves, frozen `p14` + supplementary tiers, parity check) at **`[20, 40, 60]`**.
- **Intermediate Stage 1 Milestone:** **`≥85/103` complete-word detections in EACH of `clean`, `+20 dB`, `+10 dB` at `≤1 FA/h`** (final project target remains **`98/103`** each, `≤1/103` frozen `p14` cuts, `≤1 pp` `G4b_fixed` loss, `≤128 ms`, `0` drops).
- **Stopping Rule:** Single bounded run. Stop immediately after epoch 60 review and report full curves before considering Stage 2 or any ablation.
- **Estimated Kaggle T4 Runtime** (grounded in measured `exp18` T4 logs: `275.9 s` WAV preload, `13.9 s/ep` training):
  - WAV preload: `~4.6 min`
  - Training (`60` ep × `~14–18 s/ep`): `~14–18 min`
  - `3` full dev reviews + zip archive: `~5–8 min`
  - **Total: `~24–32 min` (`~0.40–0.55 GPU hours`)**, well under `1.0 GPU hour`.
- **Kaggle Account Note:** The currently configured VM token is still `regqfc` (`29.83h / 30.00h` used; resets **`2026-12-26T00:00:00Z`**). Before pushing the private notebook, please either save a new `KAGGLE_API_TOKEN` via the credential prompt (and share its Kaggle username for `--owner`) or confirm waiting for `regqfc` quota reset.

### Decisions Requested to Proceed
1. **Approve launching this single bounded Stage 1 Kaggle T4 run (`~24–32 min`)** on branch `exp/p18-recog-first` (`14e194b`)?
2. **Kaggle account to use:** new `KAGGLE_API_TOKEN` (+ username) or wait for `regqfc` reset on Dec 26 UTC?
