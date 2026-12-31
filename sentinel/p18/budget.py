"""Detailed hardware budget, SRAM banking, bandwidth, and scheduling verifier for BCWake.

Audited model (post-Stage 1):
- Prices frame-wise transition ops (trans_pw, f_dw, SSN) at UNIQUE INPUT frame counts
  (counts[1:5]), plus AvgPool2d((1,2)), f2.mean(-1), wake MLP bias/outputs, and exact
  transition residual adds (1 add on transition blocks, 2 otherwise).
- Models both 2D activation caching (12,496 B) and 1D s-cache with dead store[5] dropped
  (4,172 B, saving 8,324 B when all blocks are transition blocks).
- Reports corrected INT8/INT16/INT32 storage (78,985 B, +19,319 B slack in 3x32 KiB).
- Reports three explicit cycle profiles:
    * 1mac_10mhz:       honest 1-MAC @ 10 MHz baseline (cold 132.54 / 137.23 ms -> MISS)
    * opt2a_2mac_10mhz: 2-MAC/cyc @ 10 MHz (cold 115.06 / 119.75 ms -> PASS)
    * opt2c_1mac_12mhz: 1-MAC/cyc @ 12 MHz (cold 110.45 / 114.36 ms -> PASS; 750 cyc/sample)
  Top-level `cold` and `warm` point to `opt2a_2mac_10mhz` (fused) and embed the
  conservative cycle counts so downstream queue checks stay honest and transparent.
"""

from math import ceil

from torch import nn

from sentinel.p17.budget import CLOCK, PERIOD, service

from .arch import BCWake, dependencies_p18
from .front import FrontV2

MACRO_MM2 = (1520.16 * 618.30) / 1e6  # IHP SG13G2 RM_IHPSG13_1P_8192x32_c4.lef


def _count_block_ops(block, f_in):
    f_out = f_in // block.f_stride
    trans_macs = block.trans_pw.weight.numel() * f_out if block.trans_pw is not None else 0
    fdw_macs = block.f_dw.weight.numel() * f_out
    tdw_macs = block.t_dw.weight.numel()  # 1D after freq mean
    tpw_macs = block.t_pw.weight.numel()  # 1D after freq mean
    row_out = block.c_out * f_out
    pool_out = (block.c_in * f_out) if (block.transition and block.f_stride > 1) else 0
    read_bytes_act = (block.c_in * f_in) * block.k_time  # rough worst-case temporal reads
    fdw_unrolled_extra = (
        block.f_dw.weight.numel() * (block.ssn.sub_bands - 1) if hasattr(block, "ssn") else 0
    )
    return {
        "transition": bool(block.transition),
        "macs": trans_macs + fdw_macs + tdw_macs + tpw_macs,
        "trans_macs": trans_macs,
        "fdw_macs": fdw_macs,
        "tdw_macs": tdw_macs,
        "tpw_macs": tpw_macs,
        "outputs": row_out + block.c_out + pool_out,
        "pool_out": pool_out,
        "residuals": row_out * (1 if block.transition else 2),
        "row_elems": row_out,
        "c_out": block.c_out,
        "f_out": f_out,
        "act_reads": read_bytes_act,
        "fdw_unrolled_extra": fdw_unrolled_extra,
    }


def _eval_job_cycles(
    *,
    name: str,
    counts: list[int],
    net: BCWake,
    stem_macs: int,
    stem_row: int,
    block_info: list[dict],
    proj_macs: int,
    wake_macs: int,
    wake_bias: int,
    bins: int,
    nz: int,
    rows: list[int],
    use_s_cache: bool,
    mac_per_cyc: int,
    clock: int,
    cycle_budget: int,
    mode: str,
):
    """Evaluate exact cycle breakdown for one cold or warm tick under a hardware profile."""
    if mode not in ("fused", "conservative"):
        raise ValueError(f"unknown mode: {mode}")
    n_mel = counts[0]
    stem_c = counts[1]
    n_emb = net.n_taps if name == "cold" else 1

    # Transition blocks execute trans_pw/f_dw/SSN once per UNIQUE INPUT frame (counts[i+1]),
    # and t_dw/t_pw once per UNIQUE OUTPUT frame (counts[i+2]).
    layer_macs = [stem_c * stem_macs]
    in_row_total = 0
    in_c_total = 0
    out_row_total = 0
    out_c_total = 0
    pool_total = 0
    res_total = 0
    act_reads_total = 0
    for i, info in enumerate(block_info):
        c_in_f = counts[i + 1]
        c_out_f = counts[i + 2]
        if info["transition"]:
            lm = c_in_f * (info["trans_macs"] + info["fdw_macs"]) + c_out_f * (
                info["tdw_macs"] + info["tpw_macs"]
            )
            in_row_total += c_in_f * info["row_elems"]
            in_c_total += c_in_f * info["c_out"]
            pool_total += c_in_f * info["pool_out"]
        else:
            lm = c_out_f * info["macs"]
        layer_macs.append(lm)
        out_row_total += c_out_f * info["row_elems"]
        out_c_total += c_out_f * info["c_out"]
        res_total += c_out_f * info["residuals"]
        act_reads_total += c_out_f * info["act_reads"]

    mac = sum(layer_macs) + n_emb * proj_macs + wake_macs
    mac_cyc = ceil(mac / mac_per_cyc)

    if mode == "fused":
        # Stream-fused trans_pw+f_dw+SSN writeback (1x row_out + c_out per input frame,
        # 1x row_out per output frame), 1 cyc/elem AvgPool2d and f2.mean.
        outputs = (
            stem_c * stem_row
            + in_row_total
            + in_c_total
            + out_row_total
            + n_emb * net.c_out
            + wake_bias
        )
        pool_mean_cyc = pool_total + in_row_total
    else:
        # Separate 4 cyc/elem passes for trans_pw, SSN, t_dw, y_out + 2 cyc/elem pool/mean.
        outputs = (
            stem_c * stem_row
            + 2 * in_row_total
            + out_c_total
            + out_row_total
            + n_emb * net.c_out
            + wake_bias
        )
        pool_mean_cyc = 2 * (pool_total + in_row_total)

    # Spectral: exact same formula as sentinel/p17/budget.py
    spectral = n_mel * (512 + 9 * (256 * 4 + 16) + 3 * bins + 2 * nz + 32 * 12 + 64)
    neural = (
        mac_cyc
        + 4 * outputs
        + 2 * res_total
        + pool_mean_cyc
        + n_emb * (net.c_out * net.f_out + net.c_out)
        + 256
    )
    pcm_gate = 2048 * 8 + 8 * (3 * 63 + 4 * 48 + 64)
    if use_s_cache:
        # 1D s-cache writes Mel rows + 1D s(t) vectors (c_out per input frame).
        transfer = 2 * n_mel * 32 + in_c_total
    else:
        transfer = 2 * n_mel * 32 + sum(
            c * r for c, r in zip(counts[1:], rows[1:], strict=True)
        )
    startup = 20000 if name == "cold" else 512
    stalls = ceil(0.08 * (spectral + neural + transfer))
    cycles = spectral + neural + pcm_gate + transfer + startup + stalls
    act_words_rw = transfer + outputs + act_reads_total

    return {
        "counts": counts,
        "layer_macs": layer_macs,
        "mac": mac,
        "mac_per_cyc": mac_per_cyc,
        "mac_cycles": mac_cyc,
        "clock_hz": clock,
        "cycle_budget": cycle_budget,
        "mode": mode,
        "s_cache": use_s_cache,
        "spectral": spectral,
        "neural": neural,
        "pool_mean_cycles": pool_mean_cyc,
        "residual_cycles": 2 * res_total,
        "pcm_gate": pcm_gate,
        "transfer": transfer,
        "startup": startup,
        "stalls": stalls,
        "cycles": cycles,
        "ms": cycles * 1000 / clock,
        "slack": cycle_budget - cycles,
        "fits_deadline": cycles <= cycle_budget,
        "sram_words_rw_est": act_words_rw + mac,
        "bw_mbs_int8": (act_words_rw + mac) / (cycles / clock) / 1e6,
    }


def estimate_p18(
    net: BCWake,
    clock: int = CLOCK,
    cycle_budget: int = PERIOD,
    *,
    use_s_cache: bool = True,
):
    """Audited planning model for BCWake: params, MACs, cache, SRAM banks, and profiles."""
    front = FrontV2()
    graph = dependencies_p18(net)
    training = sum(p.numel() for p in net.parameters())
    deployed = training - sum(p.numel() for p in net.head.parameters())

    bins = front.bank.shape[1]
    nz = int(front.bank.count_nonzero())
    width = front.bank.shape[0]

    # Stage shapes and per-frame ops
    rows = [width]  # level 0: Mel (32)
    f_cur = width // 2  # stem stride 2 -> 16
    stem_macs = net.stem_conv.weight.numel() * f_cur
    stem_row = net.stem_channels * f_cur
    rows.append(stem_row)

    block_info = []
    for b in net.blocks:
        info = _count_block_ops(b, f_cur)
        block_info.append(info)
        f_cur = info["f_out"]
        rows.append(info["row_elems"])

    proj_macs = net.proj.weight.numel()
    wake_macs = sum(m.weight.numel() for m in net.wake.modules() if isinstance(m, nn.Linear))
    wake_bias = sum(
        m.bias.numel() for m in net.wake.modules() if isinstance(m, nn.Linear) and m.bias is not None
    )
    bn_ch = sum(
        m.num_features
        for m in net.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    )
    ssn_ch = sum(b.ssn.bn.num_features for b in net.blocks if hasattr(b, "ssn"))
    ssn_unrolled_extra_bytes = sum(info["fdw_unrolled_extra"] for info in block_info)

    cold = [len(s) for s in graph]
    warm = [
        len(s - {j - (8 if i == 0 else net.step_s) for j in s})
        for i, s in enumerate(graph)
    ]

    # 2D sparse cache (old + newly produced rows across all levels, pre-prune peak)
    slots_2d = [(a + b) * r for a, b, r in zip(cold, warm, rows, strict=True)]
    # 1D s-cache: Mel ring + 1D s(t) per transition block (drops dead store[5])
    can_s_cache = all(b.transition for b in net.blocks)
    if can_s_cache:
        slots_1d = [(cold[0] + warm[0]) * rows[0]] + [
            (cold[i + 1] + warm[i + 1]) * b.c_out for i, b in enumerate(net.blocks)
        ]
    else:
        slots_1d = list(slots_2d)
    effective_s_cache = bool(use_s_cache and can_s_cache)
    slots = slots_1d if effective_s_cache else slots_2d
    emb_slots = net.n_taps * net.c_out

    # FP32 baseline accounting (same rule as sentinel/p17/budget.py)
    storage_fp32 = {
        "pcm": 16384 * 2,
        "parameters": 4 * deployed,
        "bn_statistics": 8 * bn_ch,
        "sparse_cache": 4 * sum(slots),
        "embeddings": 4 * emb_slots,
        "intermediate": 4 * (max(rows) * 2 + net.c_out * net.n_taps),
        "fft_complex": 8 * front.n,
        "power_mel": 4 * (bins + 32),
        "tables": 4 * (front.n + front.n + 2 * nz + 64),
        "gate_and_control": 2048,
    }
    banks_fp32_unpacked = {
        "pcm": storage_fp32["pcm"],
        "weights": storage_fp32["parameters"] + storage_fp32["bn_statistics"],
        "activities": (
            storage_fp32["sparse_cache"]
            + storage_fp32["embeddings"]
            + storage_fp32["intermediate"]
        ),
        "fft": storage_fp32["fft_complex"],
        "power": storage_fp32["power_mel"],
        "tables": storage_fp32["tables"],
        "gate": storage_fp32["gate_and_control"],
    }
    padded_fp32 = {k: 32768 * ceil(v / 32768) for k, v in banks_fp32_unpacked.items()}
    padded_fp32["fft"] = 2 * 32768

    # Corrected INT8/INT16/INT32 storage projection (analytical ONLY; no PTQ/QAT/RTL yet!)
    # Includes: 7 B/ch bias+requant (INT32 bias + INT16 mult + UINT8 shift), 25*4 wake bias,
    # 4 B/nz Mel w+idx, 32-bit power, 256-entry log2 LUT, 32*4 mean/invstd, and 1D s-cache.
    storage_int8_est = {
        "pcm16": 16384 * 2,
        "weights_int8": deployed - 2 * bn_ch,
        "scales_bias_requant": 7 * bn_ch + 4 * wake_bias,
        "sparse_cache_int8": sum(slots),
        "embeddings_int8": emb_slots,
        "intermediate_int8": max(rows) * 2 + emb_slots,
        "fft_complex_int16": 4 * front.n,
        "power_mel_32b_int16": 4 * bins + 2 * 32,
        "tables_mel_log2_norm": 2 * (front.n + front.n + 2 * nz + 64) + 2 * 256,
        "gate_and_control": 1024,
    }
    int8_bytes = sum(storage_int8_est.values())
    int8_banks_packed = ceil(int8_bytes / 32768)
    int8_slack = int8_banks_packed * 32768 - int8_bytes

    # Dense training MACs over 191 Mel frames (49,152-sample stream)
    frames_mel = 191
    frames = (frames_mel - net.stem_k_time) // net.stem_t_stride + 1
    dense_macs = frames * stem_macs
    for b, info in zip(net.blocks, block_info, strict=True):
        frames -= b.span
        dense_macs += frames * info["macs"]
    ticks = (frames - 1) // net.step_s
    dense_macs += frames * proj_macs + ticks * wake_macs

    common = {
        "net": net,
        "stem_macs": stem_macs,
        "stem_row": stem_row,
        "block_info": block_info,
        "proj_macs": proj_macs,
        "wake_macs": wake_macs,
        "wake_bias": wake_bias,
        "bins": bins,
        "nz": nz,
        "rows": rows,
        "use_s_cache": effective_s_cache,
    }

    def build_profile(mac_per_cyc: int, prof_clock: int, prof_budget: int):
        return {
            "cold_fused": _eval_job_cycles(
                name="cold", counts=cold, mac_per_cyc=mac_per_cyc, clock=prof_clock, cycle_budget=prof_budget, mode="fused", **common
            ),
            "cold_conservative": _eval_job_cycles(
                name="cold", counts=cold, mac_per_cyc=mac_per_cyc, clock=prof_clock, cycle_budget=prof_budget, mode="conservative", **common
            ),
            "warm_fused": _eval_job_cycles(
                name="warm", counts=warm, mac_per_cyc=mac_per_cyc, clock=prof_clock, cycle_budget=prof_budget, mode="fused", **common
            ),
            "warm_conservative": _eval_job_cycles(
                name="warm", counts=warm, mac_per_cyc=mac_per_cyc, clock=prof_clock, cycle_budget=prof_budget, mode="conservative", **common
            ),
        }

    budget_12mhz = round(cycle_budget * 12_000_000 / clock)
    prof_1mac_10 = build_profile(1, clock, cycle_budget)
    prof_opt2a = build_profile(2, clock, cycle_budget)
    prof_opt2c = build_profile(1, 12_000_000, budget_12mhz)

    # Top-level cold/warm point to opt2a_2mac_10mhz (fused), carrying conservative metrics explicitly.
    top_cold = {
        **prof_opt2a["cold_fused"],
        "profile": "opt2a_2mac_10mhz_fused",
        "conservative_cycles": prof_opt2a["cold_conservative"]["cycles"],
        "conservative_ms": prof_opt2a["cold_conservative"]["ms"],
        "conservative_slack": prof_opt2a["cold_conservative"]["slack"],
        "conservative_fits_deadline": prof_opt2a["cold_conservative"]["fits_deadline"],
    }
    top_warm = {
        **prof_opt2a["warm_fused"],
        "profile": "opt2a_2mac_10mhz_fused",
        "conservative_cycles": prof_opt2a["warm_conservative"]["cycles"],
        "conservative_ms": prof_opt2a["warm_conservative"]["ms"],
        "conservative_slack": prof_opt2a["warm_conservative"]["slack"],
        "conservative_fits_deadline": prof_opt2a["warm_conservative"]["fits_deadline"],
    }

    return {
        "deployed": deployed,
        "training": training,
        "rf_frames": net.rf_frames,
        "rf_ms": net.rf_frames * 16.0,
        "block_span": net.block_span,
        "tap_span": net.tap_span,
        "dense_train_macs": dense_macs,
        "s_cache_enabled": effective_s_cache,
        "s_cache_bytes_saved": sum(slots_2d) - sum(slots_1d),
        "slots": slots,
        "slots_1d": slots_1d,
        "slots_1d_total": sum(slots_1d),
        "slots_2d": slots_2d,
        "slots_2d_total": sum(slots_2d),
        "rows": rows,
        "bn_channels": bn_ch,
        "ssn_channels": ssn_ch,
        "ssn_unrolled_fdw_extra_bytes": ssn_unrolled_extra_bytes,
        "wake_bias_params": wake_bias,
        "fp32_storage": storage_fp32,
        "fp32_bytes_total": sum(storage_fp32.values()),
        "fp32_bank_bytes": padded_fp32,
        "fp32_padded_bytes": sum(padded_fp32.values()),
        "fp32_banks_32k": sum(v // 32768 for v in padded_fp32.values()),
        "fp32_macro_area_mm2": sum(v // 32768 for v in padded_fp32.values()) * MACRO_MM2,
        "int8_est_storage": storage_int8_est,
        "int8_est_bytes_total": int8_bytes,
        "int8_est_bytes_with_unrolled_ssn": int8_bytes + ssn_unrolled_extra_bytes,
        "int8_est_slack_bytes": int8_slack,
        "int8_est_banks_packed": int8_banks_packed,
        "int8_est_macro_area_mm2": int8_banks_packed * MACRO_MM2,
        "cold_1mac_10mhz": prof_1mac_10["cold_fused"],
        "cold_1mac_10mhz_conservative": prof_1mac_10["cold_conservative"],
        "warm_1mac_10mhz": prof_1mac_10["warm_fused"],
        "warm_1mac_10mhz_conservative": prof_1mac_10["warm_conservative"],
        "opt2a_2mac_10mhz": prof_opt2a,
        "opt2c_1mac_12mhz": prof_opt2c,
        "cold": top_cold,
        "warm": top_warm,
        "note": (
            "INT8 values are analytical projections only; no PTQ/QAT/RTL/P&R verified. "
            "Top-level cold/warm reflect opt2a_2mac_10mhz (fused); honest 1-MAC @ 10 MHz "
            "misses 128 ms and is reported under cold_1mac_10mhz."
        ),
    }


def verify_schedule_patterns(cost: dict, n_ticks: int = 28118):
    """Test worst-case 2-entry queue on always-cold, warm-after-cold, and burst-restart."""
    patterns = {
        "always_cold": [True] * n_ticks,
        "first_cold_then_warm": [i == 0 for i in range(n_ticks)],
        "restart_every_11": [i % 11 == 0 for i in range(n_ticks)],
    }
    idx = list(range(n_ticks))
    return {
        name: {k: v for k, v in service(idx, cold, cost).items() if k != "interrupts"}
        for name, cold in patterns.items()
    }


if __name__ == "__main__":
    import json

    net = BCWake()
    c = estimate_p18(net)
    print(json.dumps({**c, "queue_check": verify_schedule_patterns(c)}, indent=2))
