"""Detailed hardware budget, SRAM banking, bandwidth, and scheduling verifier for BCWake."""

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
    return {
        "macs": trans_macs + fdw_macs + tdw_macs + tpw_macs,
        "trans_macs": trans_macs,
        "fdw_macs": fdw_macs,
        "tdw_macs": tdw_macs,
        "tpw_macs": tpw_macs,
        "outputs": row_out + block.c_out + pool_out,
        "residuals": row_out * 2,
        "row_elems": row_out,
        "f_out": f_out,
        "act_reads": read_bytes_act,
    }


def estimate_p18(net: BCWake, clock: int = CLOCK, cycle_budget: int = PERIOD):
    """Exact planning model for BCWake: params, MACs, cache, SRAM banks, bandwidth, cycles."""
    front = FrontV2()
    graph = dependencies_p18(net)
    training = sum(p.numel() for p in net.parameters())
    deployed = training - sum(p.numel() for p in net.head.parameters())

    bins = front.bank.shape[1]
    nz = int(front.bank.count_nonzero())
    width = front.bank.shape[0]

    # Stage shapes and per-output-frame ops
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
    bn_ch = sum(
        m.num_features
        for m in net.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    )

    cold = [len(s) for s in graph]
    warm = [
        len(s - {j - (8 if i == 0 else net.step_s) for j in s})
        for i, s in enumerate(graph)
    ]
    # Simultaneous old + newly produced rows in sparse cache.
    slots = [(a + b) * r for a, b, r in zip(cold, warm, rows, strict=True)]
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
        "activities": storage_fp32["sparse_cache"] + storage_fp32["embeddings"] + storage_fp32["intermediate"],
        "fft": storage_fp32["fft_complex"],
        "power": storage_fp32["power_mel"],
        "tables": storage_fp32["tables"],
        "gate": storage_fp32["gate_and_control"],
    }
    padded_fp32 = {k: 32768 * ceil(v / 32768) for k, v in banks_fp32_unpacked.items()}
    padded_fp32["fft"] = 2 * 32768

    # Projected INT8/INT16 storage estimate (analytical ONLY; no INT8 model verified yet!)
    storage_int8_est = {
        "pcm16": 16384 * 2,
        "weights_int8": deployed,
        "scales_bias_int16": 2 * bn_ch + 256,
        "sparse_cache_int8": sum(slots),
        "embeddings_int8": emb_slots,
        "intermediate_int8": max(rows) * 2 + net.c_out * net.n_taps,
        "fft_complex_int16": 4 * front.n,
        "power_mel_int16": 2 * (bins + 32),
        "tables_int16": 2 * (front.n + front.n + nz + 64),
        "gate_and_control": 1024,
    }
    int8_bytes = sum(storage_int8_est.values())
    int8_banks_packed = ceil(int8_bytes / 32768)

    # Dense training MACs over 191 Mel frames (49,152-sample stream)
    frames_mel = 191
    frames = (frames_mel - net.stem_k_time) // net.stem_t_stride + 1
    dense_macs = frames * stem_macs
    for b, info in zip(net.blocks, block_info, strict=True):
        frames -= b.span
        dense_macs += frames * info["macs"]
    ticks = (frames - 1) // net.step_s
    dense_macs += frames * proj_macs + ticks * wake_macs

    data = {
        "deployed": deployed,
        "training": training,
        "rf_frames": net.rf_frames,
        "rf_ms": net.rf_frames * 16.0,
        "block_span": net.block_span,
        "tap_span": net.tap_span,
        "dense_train_macs": dense_macs,
        "slots": slots,
        "rows": rows,
        "bn_channels": bn_ch,
        "fp32_storage": storage_fp32,
        "fp32_bytes_total": sum(storage_fp32.values()),
        "fp32_bank_bytes": padded_fp32,
        "fp32_padded_bytes": sum(padded_fp32.values()),
        "fp32_banks_32k": sum(v // 32768 for v in padded_fp32.values()),
        "fp32_macro_area_mm2": sum(v // 32768 for v in padded_fp32.values()) * MACRO_MM2,
        "int8_est_storage": storage_int8_est,
        "int8_est_bytes_total": int8_bytes,
        "int8_est_banks_packed": int8_banks_packed,
        "int8_est_macro_area_mm2": int8_banks_packed * MACRO_MM2,
        "note": "INT8 values are analytical projections only; no PTQ/QAT/RTL verified.",
    }

    # Exact serial cycle & bandwidth model (1 MAC/cycle, 32-bit word single-port SRAM).
    for name, counts in (("cold", cold), ("warm", warm)):
        n = counts[0]
        stem_c = counts[1]
        layer_macs = [stem_c * stem_macs] + [
            c * info["macs"] for c, info in zip(counts[2:], block_info, strict=True)
        ]
        # Distinct embedding frames evaluated by proj_bn on this tick.
        n_emb = net.n_taps if name == "cold" else 1
        mac = sum(layer_macs) + n_emb * proj_macs + wake_macs
        outputs = stem_c * stem_row + sum(
            c * info["outputs"] for c, info in zip(counts[2:], block_info, strict=True)
        ) + n_emb * net.c_out
        residuals = sum(
            c * info["residuals"] for c, info in zip(counts[2:], block_info, strict=True)
        )
        # Spectral: exact same formula as sentinel/p17/budget.py
        spectral = n * (512 + 9 * (256 * 4 + 16) + 3 * bins + 2 * nz + 32 * 12 + 64)
        # Neural: 1 MAC/cyc + 4 cyc BN/act/wb + 2 cyc residual + 256 control
        neural = mac + 4 * outputs + 2 * residuals + n_emb * (net.c_out * net.f_out + net.c_out) + 256
        pcm_gate = 2048 * 8 + 8 * (3 * 63 + 4 * 48 + 64)
        transfer = 2 * n * 32 + sum(
            c * r for c, r in zip(counts[1:], rows[1:], strict=True)
        )
        startup = 20000 if name == "cold" else 512
        stalls = ceil(0.08 * (spectral + neural + transfer))
        cycles = spectral + neural + pcm_gate + transfer + startup + stalls
        # Memory bandwidth: bytes read/written per job (FP32 & INT8 est.)
        act_words_rw = transfer + outputs + sum(
            c * info["act_reads"] for c, info in zip(counts[2:], block_info, strict=True)
        )
        data[name] = {
            "counts": counts,
            "layer_macs": layer_macs,
            "mac": mac,
            "spectral": spectral,
            "neural": neural,
            "pcm_gate": pcm_gate,
            "transfer": transfer,
            "startup": startup,
            "stalls": stalls,
            "cycles": cycles,
            "ms": cycles * 1000 / clock,
            "slack": cycle_budget - cycles,
            "fits_deadline": cycles <= cycle_budget,
            "sram_words_rw_est": act_words_rw + mac,
            "bw_mbs_at_10mhz_int8": (act_words_rw + mac) / (cycles / clock) / 1e6,
        }
    return data


def verify_schedule_patterns(cost: dict, n_ticks: int = 28118):
    """Test worst-case 2-entry queue on always-cold, warm-after-cold, and burst-restart."""
    patterns = {
        "always_cold": [True] * n_ticks,
        "first_cold_then_warm": [i == 0 for i in range(n_ticks)],
        "restart_every_11": [i % 11 == 0 for i in range(n_ticks)],
    }
    idx = list(range(n_ticks))
    return {name: {k: v for k, v in service(idx, cold, cost).items() if k != "interrupts"} for name, cold in patterns.items()}


if __name__ == "__main__":
    import json
    net = BCWake()
    c = estimate_p18(net)
    print(json.dumps({**c, "queue_check": verify_schedule_patterns(c)}, indent=2))
