# SENTINEL — Phase 1.8 Stage 2a Report & Stage 2b Launch

**Stage 2a run:** `dakshlohchab886/sentinel-18-stage2a` (`COMPLETE`, **`27.09 min`** / `1,625.5 s`, commit `150ade3`)  
**Quota remaining (`dakshlohchab886`):** **`29.05 h / 30.00 h`** (`57.17 min` total used across Stage 1 + Stage 2a)  
**Stage 2b run (NOW LIVE):** `dakshlohchab886/sentinel-18-stage2b` (commit `da72677`, `bundle_sha256: 31afe4b7…`)

---

## 1. Stage 2a Key Results (`cut_share_frac = 0.198–0.215`, Frozen `FrontV2`)

| Model | Cutoff (`FA≤1`) | Cont Hits (`c/20/10/0/-5`) | `G4b_fixed` (`c/20/10/0/-5`) | `p14` Cuts (`ab/co`) | `ui` (`ab/co`, `/46`) | `iso` (`aux` / `wake@0`) | `cuts≤1` (`c/20/10`) |
|---|---:|---|---|---:|---:|---:|---|
| `p17_base_e40` | `3.375` | `79 / 77 / 69 / 45 / 12` | `79 / 77 / 69 / 41 / 3` | `11 / 26` | `0 / 11` | `96` / `n/a` | `38 / 25 / 14` |
| `p17b_exp18_e100` | `2.500` | `71 / 71 / 70 / 62 / 39` | `71 / 71 / 70 / 57 / 5` | `9 / 8` | `1 / 2` | `87` / `n/a` | **`55 / 56 / 57`** |
| `p18_s1_e40` (`cut=0`) | `2.125` | **`89 / 88 / 87 / 76 / 46`** | **`89 / 88 / 87 / 69 / 6`** | `85 / 84` | `38 / 40` | `100` / **`96`** | `6 / 6 / 2` |
| `p18_s2a_e10` | `2.250` | `76 / 81 / 80 / 72 / 42` | `76 / 81 / 80 / 66 / 5` | `22 / 48` | `5 / 19` | **`102`** / `92` | `34 / 29 / 23` |
| `p18_s2a_e20` | `2.375` | `75 / 77 / 75 / 65 / 30` | `75 / 77 / 75 / 59 / 4` | `14 / 40` | `1 / 16` | **`102`** / `93` | **`47 / 38 / 27`** |
| **`p18_s2a_e30`** | **`2.000`** | **`78 / 79 / 79 / 71 / 50`** | **`78 / 79 / 79 / 65 / 7`** | `21 / 46` | `4 / 18` | `100` / `91` | `25 / 20 / 8` |
| **`p18_s2a_e40`** | `3.000` | `73 / 76 / 74 / 63 / 35` | `73 / 76 / 74 / 58 / 6` | **`12 / 30`** | **`0 / 11`** | `101` / `92` | `36 / 29 / 16` |
| `p18_s2a_e50` | `2.875` | `74 / 77 / 75 / 67 / 37` | `74 / 77 / 75 / 61 / 7` | `13 / 32` | `0 / 13` | `101` / `92` | `35 / 27 / 12` |

![Stage 2a Dev Comparison](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/49d73768-aa4a-4177-95a6-3800387c7db1/p18_s2a_eval/p18_stage1_compare.png)

---

## 2. Three Exact Forensic Discoveries from Stage 2a

1. **`spike_threshold=0.0` worked dramatically:** `W3` #1 spike `bird/5fadb538_0` (`4.39` in Stage 1 `e60`) vanished from the top 6; `learn/a9ca1818_1` fell `1.77 → 0.70`; #2/#3 spikes fell `2.89 → 1.52` and `1.73 → 1.12`. Only one tick (`no/fa52ddf6_4`, `2.79`) exceeded `2.0` across 1 full hour of `W3`!
2. **Aborted `unambiguous_incomplete` hit `0/46` (`100%` perfect rejection!), while `continued` (`speech`) leaked `11/46` (`30/103` total):**
   - `cut silence` med **`-0.16`** vs `ful silence` **`+4.12`** (`4.28` gap!).
   - `cut noise` med **`+0.17`** vs `ful noise` **`+4.51`** (`4.34` gap!).
   - `cut speech` med **`+1.68`** vs `ful speech` **`+5.14`** (`p90=+4.79` — `1.84` logits hotter than `cut silence`, firing at ticks `7..11`, i.e., **right into the following word**!).
   - **Root cause found in `stage2.py:321`:** loud speech-continued followers only fired on `snr == "clean"` (`0.30 × 0.45 = 13.5%` of pairs!).
3. **`SHORT (<350 ms)` dropped `6/4/3 → 1/1/1`** because `100–250 ms` cuts overlapped fast complete `230–340 ms` `MARVIN`s (`85c60942`, `24cab2cb`, `c0e3ff37`, `3de53d23`, `2c727642`) with zero extra weighting on short complete targets.

---

## 3. Stage 2b Launched (`da72677`, `~27 min` on T4)

Every change in [p18_stage2b.yaml](file:///home/antigravity/DakshLohchab/sentinel-asic/configs/p18_stage2b.yaml) maps 1-to-1 to a verified Stage 2a finding (starting from Stage 1 `epoch_40.pt` EMA + frozen `FrontV2`):
- **Fix `continued` speech cuts:** `cut_speech_follower_prob=0.70`, `cut_speech_follower_loud_all_snr=true` (`[0.30, 0.70]` gain across `clean/+20/+10`), `cut_speech_extra_weight=1.8`.
- **Protect fast complete `MARVIN`s:** `pos_weight=2.2`, `short_pos_boost=1.6` (`dur < 350 ms`).
- **Tighter spike & cut margin:** `cut_weight=0.22`, `cut_worst_frac=0.85`, `pair_rank_weight=0.14`, `pair_margin=4.0`, `spike_weight=0.35`, `spike_threshold=-0.5`.
- **CPU dry-run verified on 4 real batches:** `cut_share_frac = 0.254–0.389` (mean **`0.330`**), `sp_vcut = 5–13 / 8–13`, `spk_t = 0.000–0.055`, `ruff` clean, `3/3` `test_stage2.py` passed.
