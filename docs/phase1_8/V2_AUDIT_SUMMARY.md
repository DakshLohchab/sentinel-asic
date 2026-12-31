# SENTINEL — Phase 1.8 Stage 1 v2 Pre-Fit Audits & Live Launch

**Branch:** `exp/p18-recog-max` @ commit `1c214c5` (branched from `exp/p18-recog-first` @ `da72677`; **not pushed**)  
**Live GPU Job:** https://www.kaggle.com/code/dakshlohchab886/sentinel-18-stage1-v2 (`is_private: true`, Tesla T4, **`RUNNING`**)  
- `bundle_sha256`: `0a4af4da4dc03117559a848b83eece0080d3d6289a01c0e824896c7038d109a9` (`58` files, zero weights embedded)  
- `front_stats_sha256`: `db3f4255b63996dbcccede6c18121d60a7e5a6efaca1de3b4a51dd5560d33c0f` (frozen Stage 1 `FrontV2`)  
- **Config:** fresh `BCWake C56_h24` (`seed=2026`), `60` ep × `120` steps, `cut_weight=0.0`, `pair_rank_weight=0.0`, `spike_weight=0.20` (`spike_threshold=0.0`, negative-only), repeat-capped confusable mining, `-6 dB` SIR overlaps, DC drift, `0.9–1.1×` speed perturbation (recomputed bounds), hard `3420 s` cap inside `1.0` GPU hour.  
- **Quota (`dakshlohchab886`):** `77.72 min` used before launch (`28.70 h / 30.00 h` remaining). Expected ETA: **`~26–32 min`** (`~17:22–17:28 UTC`).

---

## 1. Section 1 — Reference Reproduction (`PASS`, `0/450` Mismatches)
Manifest: `/home/antigravity/sentinel17_baseline/p18_v2_audit/reference_manifest.json` (`64,773 B`).  
All 7 `.pt` checkpoints verified against `.sha256` sidecars; `continuous` matches the brief table **6/6 exact** (`G4b_fixed` surfaced 1 gated-out aborted cut `marvin/826268f8_nohash_1.wav` on S2b E10/E40).

| Reference | Cutoff (`FA≤1`) | Cont / `G4b` Hits | Cont / `G4b` `p14` Cuts | `UI` (`/46`) | Both (`FA≤1 & cuts≤1`) |
|---|---:|---|---|---:|---|
| Stage 1 E40 | `2.125` | `89/88/87` / `89/88/87` | `85/84` / `85/84` | `38/40` | `7.750` → `6/6/2` |
| Stage 2a E20 | `2.375` | `75/77/75` / `75/77/75` | `14/40` / `14/40` | `1/16` | `5.875` → `47/38/27` |
| Stage 2b E10 | `1.500` | `78/79/79` / `78/79/79` | `27/40` / `26/40` | `5/14` | `5.875` → `40/36/20` |
| Stage 2b E30 | `2.875` | `73/76/75` / `73/76/75` | `12/27` / `12/27` | `1/8` | `7.125` → `16/17/4` |
| Stage 2b E40 | `1.750` | `80/81/78` / `80/81/78` | `26/42` / `25/42` | `6/14` | `7.250` → `21/13/3` |
| P1.7b Exp18 | `2.500` | `71/71/70` / `71/71/70` | `9/8` / `9/8` | `1/2` | `4.750` → `55/56/57` |

---

## 2. Section 2A — Candidate Coverage & Streaming `aux` Head (`PASS`)
Outputs: `/home/antigravity/sentinel17_baseline/p18_v2_audit/coverage/{coverage_sweep.csv,coverage_summary.json,aux_streaming_margin.json}`.

- **`≥100/103` pre-suppression candidate coverage IS ALREADY REACHABLE on Stage 1 E40:**
  - Highest joint cutoff **`c = -1.500`** → **`100 / 102 / 101`** (both `continuous` & `G4b_fixed`), `W3` raw **`126/h` cont / `95/h` fixed**, `burst=4`, `drops=0`, `late=0`.
  - Highest `≥98/103` cutoff **`c = -0.750`** → **`99 / 98 / 100`**, `W3` raw **`56/h` cont / `44/h` fixed**, `burst=3`, `drops=0`, `late=0`.
  - **Critical architecture rule:** **Never** put a low-cutoff verifier behind the latching `Decoder` (`post_supp` caps at **`96/103`**!). Dispatch on raw candidates and latch **only** on verifier `accept`.
- **Streaming `aux` 35-class head on Stage 1 E40 (`[-128, +512] ms`):**
  - `clean`: **`102 / 103`** (`13/14` deployed misses already `aux` top-1!)
  - `+20 dB`: **`100 / 103`** (`12/15` misses already `aux` top-1!)
  - `+10 dB`: **`99 / 103`** (`12/16` misses already `aux` top-1!)
  - *Conclusion:* Backbone representation already separates `99–102/103` `MARVIN`s; the binary wake head / threshold / cut separation are the bottleneck.

---

## 3. Section 2B — Fragment Causal Trace & Blinded Listening Pack (`PASS`)
Outputs: `/home/antigravity/sentinel17_baseline/p18_frag_trace/{fragment_timing.csv,fragment_timing_clean.csv,ablation_5arm.csv,trace_summary.json}` and `/home/antigravity/sentinel17_baseline/p18_listening_pack/` (`31` blinded WAVs, plots, separate `answer_key.json`, `rating_sheet.csv` marked **`UNREVIEWED`**).

- **Exact causal agreement:** `max |z_full - z_cut| = 0.0` across **`1,680` pre-divergence ticks** (0 violations).
- **Prefix confound caught in frozen `p14` (`cases()`):** end-alignment shifts `cut` forward by `100–250 ms` on **`309/309`** pairs (`noise_tape_misaligned = 103/103`).
- **Clean zero-confound start-aligned pairs:** **`0/46` `UI` triggers wake before PCM divergence** (post-divergence evidence: `57–221 ms` silence, `72–226 ms` noise, `109–560 ms` speech). Only `2/103` faint-tail sources (`bdb26021` `45.6 ms`, `4abefdf5` `25.8 ms`) wake before divergence.
- **5-arm ablation (`cutoff=2.125`, All 103 / UI 46):** `full 92/44`, `cut 72/31`, `cut+speech 78/36`, `full+sp@b 94/44`, `full+sp@cut 90/43`, **`speech_alone 0/0`** (`10` `cut+speech` rescues are following-word *interaction*, not standalone words).

---

## 4. Section 5 — Conditional Verifier Hardware Worksheet (`PASS`, Projections Only)
Worksheet: `/home/antigravity/sentinel17_baseline/p18_v2_audit/verifier_hw_worksheet.json`.  
`V_2p0k_nom` (`2,047` params, cached `16×32` Mel + `4×56` embeddings → `{reject, uncertain, accept}`):
- **SRAM:** `82,300 B` total (incl. `736 B` snapshot) — **still fits 3 × 32 KiB macros (`2.82 mm²`) with `15,420 B` free in `M2`!**
- **Cold conservative `+1V / +2V`:**
  - `Opt2a` (`2-MAC/cyc @ 10 MHz`): **`120.49 ms` (`+7.51 ms` slack) / `121.23 ms` (`+6.77 ms` slack)** — **PASS**
  - `Opt2c` (`1-MAC/cyc @ 12 MHz`): **`115.23 ms` (`+12.77 ms` slack) / `116.11 ms` (`+11.89 ms` slack)** — **PASS**
- **Synthetic FSM (`28,118` ticks × 7 scenarios × 2 profiles):** **`drops=0`, `late=0`, `max_queue=1`, `max_ext_streak≤1`, `rearm_synthesized=0`, `b2b_dropped_by_ext=0`!**

---

## 5. Section 3 — Verifier Sign-Off & Test Log
- `ruff check`: **All checks passed.**
- `.venv/bin/python -m pytest -v tests/p18/test_recog_max.py`: **`4/4 passed`** (`27.31 s`).
- Verified: zero `cal`/`test` reads, `cut_weight=0.0`, `pair_rank_weight=0.0`, `spike_term` gradient `== 0.0` on all positive/shoulder ticks & ambient streams (`spike_loss_share=0.28%`, `spike_grad_frac=7.09%`), 40-stream `speed=0.9` long-clip stress test passed, zero missing bundle imports, zero embedded weights.
