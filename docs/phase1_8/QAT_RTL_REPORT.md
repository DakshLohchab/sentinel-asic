# SENTINEL Phase 1.8 — INT8/UINT8 Quantization & IHP SG13G2 RTL Verification Log

**Branch:** `exp/p18-recog-max`  
**Status:** Full QAT v2 runs (`sentinel-18-qat-v8-c64`, `sentinel-18-qat-v4-c56`) running/queued on Kaggle Tesla T4.

---

## 1. Completed Pre-QAT `UINT8` Post-ReLU + `INT8` Weight PTQ Results (`ep=0`, Zero Training)

*(Train-only `DrawP18V2` calibration, `quantile=0.9999, margin=1.05`, exact BN & SSN unrolled folding, zero `dev`/`cal`/`test` leakage!)*

| Model | Mode | `cutoff` | Hits (`c/20/10`) | Sum (`/309`) | `FA` (`sil,W0,W1,W2,W3`) | `iso` (`aux/w≥0/w≥c`) | Sparse `G4b_fixed` Max Err (`c/10/W3`) |
|---|---|---:|---:|---:|---|---|---|
| `V8_e75` (`C64_h24`) | FP32 Baseline | `3.250` | `92 / 86 / 80` | `258` | `[0,0,0,0,0]` | `101 / 97 / 83` | — |
| **`V8_e75` (`C64_h24`)** | **`UINT8`-PTQ (`ep=0`)** | **`3.125`** | **`92 / 86 / 80`** | **`258`** | **`[0,0,0,0,0]`** | `100 / 98 / 80` | `0.107 / 5.96e-7 / 4.77e-7` |
| `V4_e70` (`C56_h24`) | FP32 Baseline | `3.000` | `89 / 88 / 83` | `260` | `[0,0,0,0,0]` | `100 / 98 / 89` | — |
| **`V4_e70` (`C56_h24`)** | **`UINT8`-PTQ (`ep=0`)** | **`2.625`** | **`89 / 91 / 87`** | **`267`** | **`[0,0,0,0,0]`** | `100 / 98 / 85` | **`9.5e-7 / 4.8e-7 / 9.5e-7`** |

> **Key Finding:** Switching post-ReLU activations from symmetric signed `INT8` (`[-127, 127]`) to hardware-authentic asymmetric `UINT8` (`[0, 255]`) + zero-truncation divisor folding eliminates PTQ loss completely (`V8_e75`: **0/0/0 hit drop** at `FA==0`; `V4_e70`: **`+7` hits over FP32** at `FA==0` with **`[0,0,0,0,0]`** across all 5 hours!).

### Verifier BN-Folded `INT8/UINT8` PTQ (`sentinel/p18/ver_ptq.py`, Train-Only Calib)

| Verifier | `fold_diff` | `W8A32` (`r / rmse / max`) | `W8A8` (`r / rmse / max`) | `w_int8` B | `meta` B (`b32+M+sh`) |
|---|---:|---|---|---:|---:|
| **`VerifV8 ep05`** (`V8_e75`) | `1.91e-6` | **`1.00000 / 0.0208 / 0.0782`** | **`0.99987 / 0.0869 / 0.5672`** | `7,256` | `2,344` |
| **`VerifV7 ep05`** (`V4_e70`) | `1.61e-6` | **`0.99997 / 0.0272 / 0.0737`** | **`0.99953 / 0.0986 / 0.8007`** | `7,176` | `2,344` |

### Zero-Truncation True-Integer Parity (`sentinel/p18/qat.py:integer_forward_verify`)

- Folding `AvgPool2d(1, f_stride)` divisor into `trans_pw` `req_m`/`b_int32`, folding `1/F_out` into `m_f2sum_to_s`, and keeping `INT16` pre-sum residual headroom cut `int_vs_fq` max error by **2.3–2.8×**:
  - `V8_e75`: `r = 0.99898`, `rmse = 0.1294`, `max_abs_err = 0.5913` (`n=272` ticks).
  - `V4_e70`: `r = 0.99789`, `rmse = 0.1827`, `max_abs_err = 0.8231` (`n=272` ticks).

---

## 2. Byte-Verified `3 × RM_IHPSG13_1P_8192x32_c4` SRAM Map (`C64_h24 + aux36 + VerifV8`)

Using `UINT8` packing for 5-bit `req_shift` values (`rtl/sentinel_p18/mem_packer.py`) and synthesized ROM/LUT for read-only Mel/log2 tables (`4,644 B`):

- **Bank 0 (`32,768 / 32,768 B`)**: `16,384 × INT16` PCM ring buffer (`1,024 ms`).
- **Bank 1 (`32,768 / 32,768 B`)**: Stage-1 `C64_h24` `INT8` weights (`8,192` words).
- **Bank 2 (`29,936 / 32,768 B`, `+2,832 B` FREE)**: Stage-1 spill (`4,304 B`) + `b_int32/req_m` (`7,316 B`) + `UINT8 req_shift` (`896 B`) + `VerifV8` (`9,036 B` w/ `UINT8` shifts) + `sparse_cache_int8` (`4,288 B`) + `Mel40` (`1,280 B`) + shared `fft/scratch` (`2,816 B`).
- **Total SRAM:** **`95,472 / 98,304 B`** (`+2.77 KiB` free inside `2.82 mm²` macro area).

---

## 3. RTL Lint & Simulation Verification (`rtl/sentinel_p18/`)

- **`verilator --lint-only -Wall`**: **0 warnings, 0 errors** across `g4b_hp_env.v`, `mac_pe_2x.v`, `sentinel_top.v`.
- **`iverilog 12.0` + `vvp tb_g4b_hp_env.v`**: **PASS** (multiplier-free HP env, sleep/wake, hang decay `80/32`).
- **`iverilog 12.0` + `vvp tb_g4b_real_wav.v`**: **PASS** (`46/46` real train Speech Commands V2 speech frames `go/004ae714_nohash_0.wav` **bit-exact**, `live_frames=17`).
- **`iverilog 12.0` + `vvp tb_mac_pe_2x.v`**: **PASS** (signed `INT8` & unsigned `UINT8` dual-MAC + Q31 dyadic requant).
- **`iverilog 12.0` + `vvp tb_mac_vectors.v`**: **PASS** (**`356/356`** real exported `V8_e75` Q31 requant vectors **bit-exact**).

*(All silicon area, power, and timing numbers remain analytical projections until full sequencer integration, Yosys synthesis, and OpenROAD P&R on IHP SG13G2.)*
