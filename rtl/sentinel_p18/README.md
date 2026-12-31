# SENTINEL Phase 1.8 — IHP SG13G2 RTL Scaffold & SRAM Bank Map

Target technology: **IHP SG13G2 `130 nm`** (`3 × RM_IHPSG13_1P_8192x32_c4`, `32 KiB` each = `98,304 B`, `2.82 mm²` macro area).  
Target architecture: **`BCWake` (`C64_h24` primary / `C56_h24` fallback) + `VerifV8` (`mf40, c=32`)**, **`Opt2a` (`2-MAC @ 10 MHz`)** or **`Opt2c` (`1-MAC @ 12 MHz`)**.

## 1. Files

| File | Purpose |
|---|---|
| `g4b_hp_env.v` | Multiplier-free `G4b_fixed` high-pass filter (`<<<6`, `-(y>>>6)`) + 256-sample frame envelope & hang timer (`80 / 32` frames). |
| `mac_pe_2x.v` | `Opt2a` dual-MAC (`2 × INT8/UINT8 × INT8 → INT32`) + bit-exact Q31 dyadic requantizer (`(acc * M + 2^(sh-1)) >>> sh`). |
| `sentinel_top.v` | Top-level synthesizable wrapper skeleton with `3 × RM_IHPSG13_1P_8192x32_c4` ports & power-aware FSM. |
| `mem_packer.py` | Packs `int8_export_ep*.npz` + `int8_manifest_ep*.json` into `$readmemh` hex images & `addr_map.json`. |
| `tb_g4b_hp_env.v` | Self-checking Verilog testbench verifying bit-exact `G4b_fixed` parity, sleep/wake, and hang decay. |
| `tb_mac_pe_2x.v` | Self-checking Verilog testbench verifying signed/unsigned dual-MAC & Q31 dyadic requantizer. |

## 2. SRAM Bank Allocation (`3 × 32 KiB = 98,304 B`)

| Bank | Macro | Contents | Bytes |
|---|---|---|---:|
| Bank 0 | `RM_IHPSG13_1P_8192x32_c4` | `16,384 × INT16` PCM ring buffer (`1,024 ms`) | `32,768` |
| Bank 1 | `RM_IHPSG13_1P_8192x32_c4` | Stage-1 `INT8` weights (`C64_h24` unrolled SSN; tail spills to Bank 2) | `32,768` |
| Bank 2 | `RM_IHPSG13_1P_8192x32_c4` | Weight spill (`4,304 B`) + `b_int32/req_m` (`7,316 B`) + `UINT8 req_shift` (`896 B`) + `VerifV8` (`9,036 B`) + sparse cache (`4,288 B`) + `Mel40` (`1,280 B`) + shared `fft/scratch` (`2,816 B`) | `29,936` *(+2,832 B free!)* |
| ROM/LUT | Synthesized logic | Read-only Mel filterbank / log2 / norm tables (`4,644 B`) | `0` SRAM |

*(Byte-verified total SRAM: **`95,472 B` / `98,304 B`** = **`+2,832 B` (`+2.77 KiB`) free** inside `3 × 32 KiB` for `C64_h24 + aux36 + VerifV8`! All area/timing/power figures remain analytical projections until full sequencer integration, Yosys synthesis, and OpenROAD P&R.)*

## 3. Verification Commands

```bash
verilator --lint-only -Wall rtl/sentinel_p18/g4b_hp_env.v rtl/sentinel_p18/mac_pe_2x.v rtl/sentinel_p18/sentinel_top.v
iverilog -g2005 -o /tmp/tb_g4b rtl/sentinel_p18/g4b_hp_env.v rtl/sentinel_p18/tb_g4b_hp_env.v && vvp /tmp/tb_g4b
iverilog -g2005 -o /tmp/tb_mac rtl/sentinel_p18/mac_pe_2x.v rtl/sentinel_p18/tb_mac_pe_2x.v && vvp /tmp/tb_mac
```
