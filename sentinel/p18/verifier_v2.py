"""Phase 1.8 Conditional Endpoint Verifier v2 (shortcut-free, hard-neg enriched, calibrated).

Reuses VerifV1, load_frozen_stage1, decode_verifier_stream, evaluate_verifier_dev,
accept_score, and objective_verifier directly from sentinel.p18.verifier.

Fixes the 3 root causes discovered in Verifier v1:
1. Zero clean-vs-noisy shortcut: every paired (full, cut) draws an SNR from the
   same matched distribution [clean/20/10/0] and shares that exact noise bed
   across both twins and all contexts (no forced digital zero on cuts!). Logs
   clean_frac and bed_rms quantiles per class in mining_summary.json.
2. 10x richer hard negatives: mines up to 1,800 min (30 h) of train-only W1/W2/W3
   chatter at neg_cand_cutoff=-2.25 with confusable_prob=0.60 and repeat cap,
   plus premature mid-word ticks ([-512, -128) ms).
3. Overfitting/calibration fix: 30 epochs, review=[5,10,15,20,30], dropout=0.20,
   weight_decay=0.01, train-only Gaussian noise on mel_tail (0.05) & emb (0.03),
   positive-preserving loss weights, precomputed dev features (5x faster review),
   and saved raw dev score NPZ for the best checkpoint.
"""

import copy
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from sentinel.download import digest
from sentinel.p11.bench import bounds, circular, tapered
from sentinel.p13.data import component, encode, rms, scene
from sentinel.p14.fragments import cases
from sentinel.p17.decode import FIRST, STEP
from sentinel.p17.evaluate import NEG, PRIMARY
from sentinel.p17.model import activity
from sentinel.p17.scenes import LAST_OTHER, N

from .arch import RING_FRAMES, BCWake
from .front import FrontV2
from .recog_max import DEFAULT_CONFUSABLE
from .scenes import KINDS
from .verifier import (
    CLS_CUT_AB,
    CLS_CUT_CO,
    CLS_FULL,
    CLS_NEG,
    VerifV1,
    _build_clean_start_aligned_probes,
    _build_train_speaker_pools,
    accept_score,
    build_verifier,
    evaluate_verifier_dev,
    extract_tick_features_batch,
    load_frozen_stage1,
    objective_verifier,
)


def _bed_stats(labels: np.ndarray, is_clean: np.ndarray, bed_rms: np.ndarray) -> dict:
    out = {}
    for c in range(4):
        m = labels == c
        if not m.any():
            out[str(c)] = {"count": 0, "clean_frac": None, "bed_rms_p10_p50_p90": None}
            continue
        br = bed_rms[m]
        out[str(c)] = {
            "count": int(m.sum()),
            "clean_frac": float(is_clean[m].mean()),
            "bed_rms_p10_p50_p90": [float(v) for v in np.quantile(br, [0.1, 0.5, 0.9])],
        }
    return out


def mine_verifier_v2_dataset(
    net: BCWake,
    front: FrontV2,
    train_split,
    cfg: dict,
    *,
    wav_cache: dict | None = None,
    device: str = "cuda",
):
    """Shortcut-free train-only candidate miner with 10x richer hard negatives."""
    t0 = time.monotonic()
    mcfg = cfg["mining"]
    cand_cutoff = float(cfg["cand_cutoff"])
    neg_cutoff = float(mcfg.get("neg_cand_cutoff", -2.25))
    mel_frames = int(cfg["verifier"]["mel_frames"])
    rng = np.random.default_rng(int(cfg["seed"]) + 1202)
    yes, no = _build_train_speaker_pools(train_split)
    conf_words = set(mcfg.get("confusable_words", DEFAULT_CONFUSABLE))
    no_conf = [p for p in no if p.split("/")[0] in conf_words] or no

    tapes = [circular(x) for x in train_split.noise.values()]
    tapes_norm = [x / max(1e-9, rms(x)) for x in tapes]
    noise_names = list(train_split.noise)

    def read(path):
        if wav_cache is not None and path in wav_cache:
            return wav_cache[path]
        return train_split.read(path, 16000)

    def rand_bed(snr):
        if snr == "clean":
            return np.zeros(N, dtype=np.float64)
        idx = int(rng.integers(len(noise_names)))
        src = train_split.noise[noise_names[idx]]
        st = int(rng.integers(len(src) - N + 1))
        seg = src[st : st + N].astype(np.float64)
        return seg * (0.012 * 10 ** rng.uniform(-0.3, 0.3) / max(1e-9, rms(seg)))

    feat_buf = {
        "mel_tail": [],
        "emb": [],
        "aux": [],
        "z_wake": [],
        "label": [],
        "weight": [],
        "is_faint": [],
        "is_clean": [],
        "bed_rms": [],
    }
    counts = Counter()

    def push(feats, labels_arr, weights_arr, clean_arr, brms_arr, faint_arr=None):
        if feats is None or len(labels_arr) == 0:
            return
        feat_buf["mel_tail"].append(feats["mel_tail"].astype(np.float16))
        feat_buf["emb"].append(feats["emb"].astype(np.float16))
        feat_buf["aux"].append(feats["aux"].astype(np.float16))
        feat_buf["z_wake"].append(feats["z_wake"].astype(np.float32))
        feat_buf["label"].append(labels_arr.astype(np.int64))
        feat_buf["weight"].append(weights_arr.astype(np.float32))
        feat_buf["is_clean"].append(clean_arr.astype(np.bool_))
        feat_buf["bed_rms"].append(brms_arr.astype(np.float32))
        if faint_arr is None:
            faint_arr = np.zeros(len(labels_arr), dtype=np.bool_)
        feat_buf["is_faint"].append(faint_arr.astype(np.bool_))

    # 1. Positives + premature/far neg ticks (balanced clean & noisy)
    n_pos = int(mcfg.get("n_pos_streams", 8000))
    conds = mcfg["conditions"]
    probs = mcfg["probabilities"]
    bs = 64
    for b0 in range(0, n_pos, bs):
        cur_bs = min(bs, n_pos - b0)
        pcms = np.zeros((cur_bs, N), dtype=np.float32)
        meta_pos = []
        for j in range(cur_bs):
            snr = str(rng.choice(conds, p=probs))
            bed = rand_bed(snr)
            brms_j = float(rms(bed))
            mix = bed.copy()
            kind = KINDS[(b0 + j) % len(KINDS)]
            p_m = yes[int(rng.integers(len(yes)))]
            x = tapered(read(p_m))
            a, b = bounds(x)
            end = int(rng.integers(FIRST, 40961))
            onset = end - (b - a)
            if kind in ("interrupt", "fragment", "overlap"):
                p_o = no[int(rng.integers(len(no)))]
                ox = tapered(read(p_o))
                oa, ob = bounds(ox)
                if kind == "fragment":
                    ob = oa + max(400, (ob - oa) // 2)
                if kind == "overlap":
                    past = int(rng.integers(0, int(mcfg.get("overlap_past_max", 4800)) + 1)) if rng.random() < 0.5 else -320
                    oe = min(LAST_OTHER, max(6400, end + past))
                else:
                    oe = max(6400, min(LAST_OTHER, end - 960, onset + 1280))
                os_ = max(0, oe - (ob - oa))
                od = min(ob - oa, LAST_OTHER - os_)
                if od > 80:
                    sp = tapered(ox[oa : oa + od])
                    fac = float(10 ** rng.uniform(-0.3, 0.3)) if snr == "clean" else float(10 ** (float(snr) / 20) * rms(bed[os_ : os_ + od]) / max(1e-10, rms(sp)))
                    mix[os_ : os_ + od] += fac * sp
            if kind == "transient":
                t_tr = max(0, onset - 3200)
                mix[t_tr : t_tr + 3200] += rng.normal(0, 0.06, 3200) * np.hanning(3200)
            if rng.random() < 0.30 and end <= LAST_OTHER - 4800:
                p_f = no[int(rng.integers(len(no)))]
                fx = tapered(read(p_f))
                fa, fb = bounds(fx)
                fd = min(fb - fa, LAST_OTHER - end)
                if fd > 80:
                    sp = tapered(fx[fa : fa + fd])
                    fac = float(10 ** rng.uniform(-0.3, 0.3)) if snr == "clean" else float(10 ** (float(snr) / 20) * rms(bed[end : end + fd]) / max(1e-10, rms(sp)))
                    mix[end : end + fd] += fac * sp
            off = end - b
            src0 = max(0, -off)
            dst0 = max(0, off)
            nw = np.pad(bed[dst0 : dst0 + 16000], (src0, max(0, 16000 - src0 - min(16000 - src0, N - dst0))))[:16000]
            y, _, _, _ = component(x, nw, snr, float(10 ** rng.uniform(-0.3, 0.3)))
            nt = min(len(y) - src0, N - dst0)
            mix[dst0 : dst0 + nt] += y[src0 : src0 + nt]
            sc = min(1.0, 0.98 / max(1e-12, float(np.abs(mix).max())))
            pcms[j] = encode(mix, Counter(), "p", sc)
            meta_pos.append((end, snr == "clean", brms_j * sc))

        raw = extract_tick_features_batch(net, front, pcms, mel_frames=mel_frames, device=device)
        m_l, e_l, a_l, z_l, lbls, wts, clns, brms_l = [], [], [], [], [], [], [], []
        for j, (end, is_cln, br_j) in enumerate(meta_pos):
            zw = raw["z_wake"][j]
            times = FIRST + STEP * np.arange(len(zw))
            delay = times - end
            cand = zw >= cand_cutoff
            pos_m = cand & (delay >= 0) & (delay <= 3 * STEP)
            prem_m = (zw >= neg_cutoff) & (delay >= -4 * STEP) & (delay < -STEP)
            far_m = cand & (delay > 4 * STEP)
            idx_j = np.flatnonzero(pos_m | prem_m | far_m)
            if len(idx_j) == 0:
                continue
            m_l.append(raw["mel_tail"][j, idx_j])
            e_l.append(raw["emb"][j, idx_j])
            a_l.append(raw["aux"][j, idx_j])
            z_l.append(zw[idx_j])
            for idx in idx_j:
                clns.append(is_cln)
                brms_l.append(br_j)
                if pos_m[idx]:
                    lbls.append(CLS_FULL)
                    wts.append(1.0)
                    counts["pos_full"] += 1
                else:
                    lbls.append(CLS_NEG)
                    wts.append(1.0)
                    counts["pos_premature_neg" if prem_m[idx] else "pos_far_neg"] += 1
        if lbls:
            push(
                {"mel_tail": np.concatenate(m_l), "emb": np.concatenate(e_l), "aux": np.concatenate(a_l), "z_wake": np.concatenate(z_l)},
                np.asarray(lbls),
                np.asarray(wts),
                np.asarray(clns),
                np.asarray(brms_l),
            )

    # 2. Paired (full, cut) mining with IDENTICAL matched SNR bed on BOTH twins across ALL contexts!
    n_pairs = int(mcfg.get("n_cut_pairs", 6000))
    p_conds = mcfg.get("pair_conditions", ["clean", "20", "10", "0"])
    p_probs = mcfg.get("pair_probabilities", [0.30, 0.25, 0.25, 0.20])
    cut_lo = int(mcfg.get("cut_min_samples", 1600))
    cut_hi = int(mcfg.get("cut_max_samples", 4000))
    faint_thr = float(mcfg.get("faint_rms_threshold", 0.012))
    faint_w = float(mcfg.get("faint_sample_weight", 0.35))
    start_p = float(mcfg.get("start_aligned_prob", 0.50))
    fade_p = float(mcfg.get("fade80_prob", 0.50))
    sp_prob = float(mcfg.get("speech_follower_prob", 0.35))
    fg_lo, fg_hi = mcfg.get("speech_follower_range", [0.30, 0.80])

    for b0 in range(0, n_pairs, bs // 2):
        cur_p = min(bs // 2, n_pairs - b0)
        pcms = np.zeros((cur_p * 2, N), dtype=np.float32)
        meta_p = []
        for j in range(cur_p):
            p_m = yes[int(rng.integers(len(yes)))]
            x_raw = read(p_m)
            a, b = bounds(x_raw)
            cut_len = int(rng.integers(cut_lo, cut_hi + 1))
            cut_idx = max(0, b - cut_len)
            rem = max(0, cut_idx - a)
            rrms = float(rms(x_raw[cut_idx:b])) if cut_idx < b else 0.0
            is_faint = rrms < faint_thr

            # Draw SNR ONCE and share exact bed across full & cut, regardless of follower!
            snr = str(rng.choice(p_conds, p=p_probs))
            bed = rand_bed(snr)
            brms_j = float(rms(bed))
            has_speech = rng.random() < sp_prob
            start_aligned = rng.random() < start_p
            do_fade = rng.random() < fade_p

            stop = 16000 + int(rng.integers(-1024, 1024)) + b
            stop = max(FIRST + 256, min(32768, stop))
            cut_pos = (stop - b + cut_idx) if start_aligned else stop

            base_f = bed.copy()
            base_c = bed.copy()
            if has_speech:
                p_o = no[int(rng.integers(len(no)))]
                tk_raw = read(p_o)
                ta, tb = bounds(tk_raw)
                tk = tk_raw[ta:].copy()
                if len(tk) >= 80:
                    tk[:80] *= np.linspace(0, 1, 80)
                if snr == "clean":
                    talk_gain = float(rng.uniform(float(fg_lo), float(fg_hi)))
                else:
                    tk_rms = max(1e-10, rms(tk_raw[ta:tb]))
                    talk_gain = float(10 ** (float(snr) / 20) * brms_j / tk_rms)
                nf = min(len(tk), N - stop)
                base_f[stop : stop + nf] += tk[:nf] * talk_gain
                nc = min(len(tk), N - cut_pos)
                base_c[cut_pos : cut_pos + nc] += tk[:nc] * talk_gain

            # Shared target scaling relative to the shared bed!
            off_f = stop - b
            src0 = max(0, -off_f)
            dst0 = max(0, off_f)
            nw = np.pad(bed[dst0 : dst0 + 16000], (src0, max(0, 16000 - src0 - min(16000 - src0, N - dst0))))[:16000]
            y_full, _, _, _ = component(x_raw, nw, snr, float(10 ** rng.uniform(-0.3, 0.3)))

            seg_f = y_full[:b].copy()
            if do_fade and len(seg_f):
                fd = min(80, len(seg_f))
                seg_f[-fd:] *= np.linspace(1, 0, fd)
            sf = stop - b
            if sf < 0:
                seg_f = seg_f[-sf:]
                sf = 0
            ef = min(N, sf + len(seg_f))
            base_f[sf:ef] += seg_f[: ef - sf]

            seg_c = y_full[:cut_idx].copy()
            if do_fade and len(seg_c):
                fd = min(80, len(seg_c))
                seg_c[-fd:] *= np.linspace(1, 0, fd)
            sc_i = cut_pos - cut_idx
            if sc_i < 0:
                seg_c = seg_c[-sc_i:]
                sc_i = 0
            ec_i = min(N, sc_i + len(seg_c))
            base_c[sc_i:ec_i] += seg_c[: ec_i - sc_i]

            gain = min(1.0, 0.98 / max(1e-12, float(np.abs(base_f).max()), float(np.abs(base_c).max())))
            pcms[2 * j] = encode(base_f, Counter(), "f", gain)
            pcms[2 * j + 1] = encode(base_c, Counter(), "c", gain)
            meta_p.append((stop, cut_pos, has_speech, start_aligned, is_faint, snr == "clean", brms_j * gain, rem))

        raw = extract_tick_features_batch(net, front, pcms, mel_frames=mel_frames, device=device)
        m_l, e_l, a_l, z_l, lbls, wts, fts, clns, brms_l = [], [], [], [], [], [], [], [], []
        for j, (stop, cut_pos, has_speech, start_aligned, is_faint, is_cln, br_j, _rem) in enumerate(meta_p):
            times = FIRST + STEP * np.arange(raw["z_wake"].shape[1])
            zw_f = raw["z_wake"][2 * j]
            pf = np.flatnonzero((zw_f >= cand_cutoff) & (times >= stop) & (times <= stop + 3 * STEP))
            if len(pf):
                m_l.append(raw["mel_tail"][2 * j, pf])
                e_l.append(raw["emb"][2 * j, pf])
                a_l.append(raw["aux"][2 * j, pf])
                z_l.append(zw_f[pf])
                lbls.extend([CLS_FULL] * len(pf))
                wts.extend([1.0] * len(pf))
                fts.extend([False] * len(pf))
                clns.extend([is_cln] * len(pf))
                brms_l.extend([br_j] * len(pf))
                counts["pair_full"] += len(pf)
            # Cut twin: post-divergence only for start-aligned pairs!
            zw_c = raw["z_wake"][2 * j + 1]
            after_div = (times > cut_pos) if start_aligned else (times >= cut_pos - 256)
            pc = np.flatnonzero((zw_c >= cand_cutoff) & after_div)
            if len(pc):
                c_lbl = CLS_CUT_CO if has_speech else CLS_CUT_AB
                w_val = faint_w if is_faint else 1.0
                m_l.append(raw["mel_tail"][2 * j + 1, pc])
                e_l.append(raw["emb"][2 * j + 1, pc])
                a_l.append(raw["aux"][2 * j + 1, pc])
                z_l.append(zw_c[pc])
                lbls.extend([c_lbl] * len(pc))
                wts.extend([w_val] * len(pc))
                fts.extend([is_faint] * len(pc))
                clns.extend([is_cln] * len(pc))
                brms_l.extend([br_j] * len(pc))
                counts["pair_cut_co" if has_speech else "pair_cut_ab"] += len(pc)
        if lbls:
            push(
                {"mel_tail": np.concatenate(m_l), "emb": np.concatenate(e_l), "aux": np.concatenate(a_l), "z_wake": np.concatenate(z_l)},
                np.asarray(lbls),
                np.asarray(wts),
                np.asarray(clns),
                np.asarray(brms_l),
                np.asarray(fts),
            )

    # 3. 10x richer chatter hard negatives (up to 1,800 min @ neg_cand_cutoff=-2.25, confusable_prob=0.60)
    n_min = int(mcfg.get("n_neg_minutes", 1800))
    neg_conds = mcfg.get("neg_conditions", ["clean", "20", "10", "0", "-5"])
    neg_probs = mcfg.get("neg_probabilities", [0.20, 0.25, 0.25, 0.20, 0.10])
    max_neg_ticks = int(mcfg.get("max_neg_ticks", 18000))
    max_rep = int(mcfg.get("max_neg_source_repeats", 4))
    conf_p = float(mcfg.get("confusable_prob", 0.60))

    neg_uses = Counter()
    no_perm = rng.permutation(no).tolist()
    conf_perm = rng.permutation(no_conf).tolist()
    no_cur = conf_cur = 0

    def next_no():
        nonlocal no_cur, no_perm, conf_cur, conf_perm
        use_conf = rng.random() < conf_p
        pool = no_conf if use_conf else no
        for _ in range(64):
            if use_conf:
                if conf_cur >= len(conf_perm):
                    conf_perm = rng.permutation(no_conf).tolist()
                    conf_cur = 0
                p = conf_perm[conf_cur]
                conf_cur += 1
            else:
                if no_cur >= len(no_perm):
                    no_perm = rng.permutation(no).tolist()
                    no_cur = 0
                p = no_perm[no_cur]
                no_cur += 1
            if neg_uses[p] < max_rep:
                neg_uses[p] += 1
                return p
        p = pool[int(rng.integers(len(pool)))]
        neg_uses[p] += 1
        return p

    neg_collected = 0
    minute_len = 60 * 16000
    chunk_bs = 8
    ring_offset = (RING_FRAMES - net.rf_frames) * 256
    for m0 in range(0, n_min, chunk_bs):
        if neg_collected >= max_neg_ticks:
            break
        cur_m = min(chunk_bs, n_min - m0)
        batch_min = np.zeros((cur_m, minute_len), dtype=np.float32)
        min_meta = []
        for j in range(cur_m):
            snr = str(rng.choice(neg_conds, p=neg_probs))
            if snr == "clean":
                bed_m = np.zeros(minute_len, dtype=np.float64)
            else:
                k_m = m0 + j
                bed_m = sum(
                    np.take(t, np.arange(k_m * minute_len, (k_m + 1) * minute_len), mode="wrap")
                    for t in tapes_norm
                ) / math.sqrt(len(tapes_norm))
                bed_m *= 0.012 * 10 ** rng.uniform(-0.3, 0.3)
            brms_m = float(rms(bed_m))
            mix = bed_m.copy()
            mode = (m0 + j) % 3
            if mode == 0:
                secs = [0.4 + i * 58.3 / 36 + float(rng.uniform(-0.2, 0.2)) for i in range(37)]
            elif mode == 1:
                secs = [15 * i + 1 + t for i in range(4) for t in np.cumsum([0, *rng.uniform(0.45, 1.05, 4)])]
            else:
                secs = [float(i * 3.0 + rng.uniform(0.1, 1.8)) for i in range(19)]
            for s_t in secs:
                st = int(s_t * 16000)
                if st < 0 or st + 16000 > minute_len:
                    continue
                x = tapered(read(next_no()))
                y, _, _, _ = component(x, bed_m[st : st + 16000], snr, float(10 ** rng.uniform(-0.3, 0.3)))
                mix[st : st + 16000] += y
            sc = min(1.0, 0.98 / max(1e-12, float(np.abs(mix).max())))
            batch_min[j] = encode(mix, Counter(), "n", sc)
            min_meta.append((snr == "clean", brms_m * sc))

        seg_t = torch.as_tensor(batch_min[:, ring_offset:], device=device, dtype=torch.float32)
        with torch.inference_mode():
            mel = front(seg_t)
            h = net.encode(mel[:, None])
            ordered, _ = net.ticks_from_emb(h)
            zw_np = net.wake(ordered).squeeze(-1).cpu().numpy()
            m_l, e_l, a_l, z_l, clns, brms_l = [], [], [], [], [], []
            for j in range(cur_m):
                idxs = np.flatnonzero(zw_np[j] >= neg_cutoff)
                if len(idxs) == 0:
                    continue
                # Respect cap
                room = max_neg_ticks - neg_collected
                if room <= 0:
                    break
                if len(idxs) > room:
                    # Prefer hardest ticks
                    top = np.argsort(-zw_np[j, idxs])[:room]
                    idxs = np.sort(idxs[top])
                idx_t = torch.as_tensor(idxs, device=device, dtype=torch.long)
                emb4 = ordered[j, idx_t].view(len(idxs), net.n_taps, net.c_out)
                aux_j = net.head(emb4.mean(dim=-2))
                ends_m = (net.rf_frames - 1) + 8 * idxs
                mt = torch.stack([mel[j, e - mel_frames + 1 : e + 1, :] for e in ends_m], dim=0)
                m_l.append(mt.cpu().numpy())
                e_l.append(emb4.cpu().numpy())
                a_l.append(aux_j.cpu().numpy())
                z_l.append(zw_np[j, idxs])
                is_cln, br_m = min_meta[j]
                clns.extend([is_cln] * len(idxs))
                brms_l.extend([br_m] * len(idxs))
                neg_collected += len(idxs)
            if z_l:
                push(
                    {"mel_tail": np.concatenate(m_l), "emb": np.concatenate(e_l), "aux": np.concatenate(a_l), "z_wake": np.concatenate(z_l)},
                    np.full(len(clns), CLS_NEG, dtype=np.int64),
                    np.ones(len(clns), dtype=np.float32),
                    np.asarray(clns),
                    np.asarray(brms_l),
                )
                counts["chatter_hard_neg"] += len(clns)

    data = {k: np.concatenate(v, axis=0) for k, v in feat_buf.items()}
    info = {
        "total_candidates": len(data["label"]),
        "class_counts": {str(c): int((data["label"] == c).sum()) for c in range(4)},
        "class_balance_stats": _bed_stats(data["label"], data["is_clean"], data["bed_rms"]),
        "faint_count": int(data["is_faint"].sum()),
        "neg_minutes_scanned": n_min,
        "neg_cand_cutoff": neg_cutoff,
        "mining_counts": dict(counts),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    print("MINED VERIFIER V2 DATA:", json.dumps(info, indent=2), flush=True)
    return data, info


@torch.inference_mode()
def precompute_dev_bcwake_features(net: BCWake, front: FrontV2, dev_split, cfg: dict, *, device: str = "cuda"):
    """Run frozen BCWake ONCE across all 10 dev streams, 721 probes, and 103x3 clean cuts."""
    if set(dev_split.noise) != {"running_tap"}:
        raise ValueError("development only")
    t0 = time.monotonic()
    mel_frames = int(cfg["verifier"]["mel_frames"])
    cand_cutoff = float(cfg["cand_cutoff"])
    ring_offset = (RING_FRAMES - net.rf_frames) * 256

    def extract_stream_sparse(chunks):
        x = np.concatenate(chunks)
        n_ticks = max(0, 1 + (len(x) - FIRST) // STEP)
        zw_all = []
        cand_map = {}  # abs_tick -> None (actually collect packed arrays)
        mt_l, em_l, ax_l, zw_sel_l, idx_l = [], [], [], [], []
        chunk_ticks = 468
        for tk0 in range(0, n_ticks, chunk_ticks):
            tk1 = min(n_ticks, tk0 + chunk_ticks)
            s0 = ring_offset + tk0 * STEP
            s1 = FIRST + (tk1 - 1) * STEP
            seg = torch.as_tensor(x[s0:s1][None], device=device, dtype=torch.float32)
            mel = front(seg)
            h = net.encode(mel[:, None])
            ordered, _ = net.ticks_from_emb(h)
            zw = net.wake(ordered).squeeze(-1)[0]
            zw_np = zw.cpu().numpy()
            zw_all.append(zw_np)
            # Need candidate ticks AND t+1 ticks (for ext1)
            need = zw_np >= cand_cutoff
            need[1:] |= zw_np[:-1] >= cand_cutoff
            # Also handle previous chunk boundary
            if tk0 > 0 and zw_all[-2][-1] >= cand_cutoff:
                need[0] = True
            idxs = np.flatnonzero(need)
            if len(idxs):
                emb4 = ordered[0].view(len(zw_np), net.n_taps, net.c_out)
                aux = net.head(emb4.mean(dim=-2))
                st = torch.as_tensor(idxs, device=device, dtype=torch.long)
                ends_m = (net.rf_frames - 1) + 8 * idxs
                mt = torch.stack([mel[0, e - mel_frames + 1 : e + 1, :] for e in ends_m], dim=0)
                mt_l.append(mt.cpu().numpy().astype(np.float16))
                em_l.append(emb4[st].cpu().numpy().astype(np.float16))
                ax_l.append(aux[st].cpu().numpy().astype(np.float16))
                zw_sel_l.append(zw_np[idxs].astype(np.float32))
                idx_l.append((idxs + tk0).astype(np.int64))
        _ = cand_map
        return {
            "zw": np.concatenate(zw_all),
            "sel_idx": np.concatenate(idx_l) if idx_l else np.empty(0, np.int64),
            "mel_tail": np.concatenate(mt_l) if mt_l else np.empty((0, mel_frames, 32), np.float16),
            "emb": np.concatenate(em_l) if em_l else np.empty((0, net.n_taps, net.c_out), np.float16),
            "aux": np.concatenate(ax_l) if ax_l else np.empty((0, net.n_classes), np.float16),
            "z_sel": np.concatenate(zw_sel_l) if zw_sel_l else np.empty(0, np.float32),
        }

    streams = {}
    for c in PRIMARY + NEG + ("0", "-5"):
        chunks, rows = [], []
        for x, _twin, r, ledger in scene(dev_split, "marvin", "dev", c, 60 if c in NEG else None):
            if ledger["mix_post_samples"]:
                raise ValueError("clipping")
            chunks.append(x)
            rows.extend(r)
        ends = [r["end"] for r in rows if r["target"]]
        live = activity(chunks)[63::8]
        ex = extract_stream_sparse(chunks)
        assert len(ex["zw"]) == len(live)
        streams[c] = {**ex, "live": live, "ends": ends, "rows": rows}

    # Frozen p14 probes (721)
    p_meta, p_audio, p_live = [], [], []
    for p, c, u, x, g, info in cases(dev_split, "marvin"):
        enc = encode(x, Counter(), c, g)
        p_audio.append(enc)
        p_live.append(activity([enc])[63::8])
        p_meta.append({"path": p, "context": c, "kind": u, "meta": info})
    p_raw = []
    for i in range(0, len(p_audio), 64):
        p_raw.append(extract_tick_features_batch(net, front, np.stack(p_audio[i : i + 64]), mel_frames=mel_frames, device=device))
    probes = {
        "zw": np.concatenate([r["z_wake"] for r in p_raw]),
        "mel_tail": np.concatenate([r["mel_tail"] for r in p_raw]).astype(np.float16),
        "emb": np.concatenate([r["emb"] for r in p_raw]).astype(np.float16),
        "aux": np.concatenate([r["aux"] for r in p_raw]).astype(np.float16),
        "live": np.stack(p_live),
        "meta": p_meta,
    }

    # Clean start-aligned 103x3 pairs
    c_items = _build_clean_start_aligned_probes(dev_split)
    c_audio = np.stack([it[3] for it in c_items])
    c_live = np.stack([activity([it[3]])[63::8] for it in c_items])
    c_raw = []
    for i in range(0, len(c_audio), 64):
        c_raw.append(extract_tick_features_batch(net, front, c_audio[i : i + 64], mel_frames=mel_frames, device=device))
    clean_cuts = {
        "zw": np.concatenate([r["z_wake"] for r in c_raw]),
        "mel_tail": np.concatenate([r["mel_tail"] for r in c_raw]).astype(np.float16),
        "emb": np.concatenate([r["emb"] for r in c_raw]).astype(np.float16),
        "aux": np.concatenate([r["aux"] for r in c_raw]).astype(np.float16),
        "live": c_live,
        "items": c_items,
    }
    print(f"Precomputed frozen BCWake dev features in {time.monotonic() - t0:.1f}s", flush=True)
    return {"streams": streams, "probes": probes, "clean_cuts": clean_cuts}


@torch.inference_mode()
def score_precomputed_dev(dev_feats: dict, ver: VerifV1, cfg: dict, *, device: str = "cuda"):
    """Score VerifV1 on precomputed frozen BCWake dev features in <2 seconds."""
    ver.eval()
    cand_cutoff = float(cfg["cand_cutoff"])

    def score_packed(mt_np, em_np, ax_np, zw_np):
        n = len(zw_np)
        out = np.full(n, -np.inf, dtype=np.float32)
        for i in range(0, n, 512):
            mt = torch.as_tensor(mt_np[i : i + 512], device=device, dtype=torch.float32)
            em = torch.as_tensor(em_np[i : i + 512], device=device, dtype=torch.float32)
            ax = torch.as_tensor(ax_np[i : i + 512], device=device, dtype=torch.float32)
            zz = torch.as_tensor(zw_np[i : i + 512], device=device, dtype=torch.float32)
            out[i : i + 512] = accept_score(ver(mt, em, zz, ax)).cpu().numpy()
        return out

    streams = {}
    for c, v in dev_feats["streams"].items():
        sv = np.full(len(v["zw"]), -np.inf, dtype=np.float32)
        if len(v["sel_idx"]):
            sv[v["sel_idx"]] = score_packed(v["mel_tail"], v["emb"], v["aux"], v["z_sel"])
        streams[c] = {"zw": v["zw"], "sv": sv, "live": v["live"], "ends": v["ends"], "rows": v["rows"]}

    def score_grid_block(blk):
        zw = blk["zw"]
        B, T = zw.shape
        sv = np.full((B, T), -np.inf, dtype=np.float32)
        need = zw >= cand_cutoff
        need[:, 1:] |= zw[:, :-1] >= cand_cutoff
        bi, ti = np.nonzero(need)
        if len(bi):
            sv[bi, ti] = score_packed(blk["mel_tail"][bi, ti], blk["emb"][bi, ti], blk["aux"][bi, ti], zw[bi, ti])
        return zw, sv

    p_zw, p_sv = score_grid_block(dev_feats["probes"])
    c_zw, c_sv = score_grid_block(dev_feats["clean_cuts"])
    return {
        "streams": streams,
        "probes": (p_zw, p_sv, dev_feats["probes"]["live"], dev_feats["probes"]["meta"]),
        "clean_cuts": (c_zw, c_sv, dev_feats["clean_cuts"]["live"], dev_feats["clean_cuts"]["items"]),
    }


def save_dev_scores_npz(pre: dict, path: Path):
    arrays = {}
    for c, v in pre["streams"].items():
        arrays[f"{c}_zw"] = v["zw"].astype(np.float32)
        arrays[f"{c}_sv"] = v["sv"].astype(np.float32)
        arrays[f"{c}_live"] = v["live"].astype(np.bool_)
    arrays["probe_zw"] = pre["probes"][0].astype(np.float32)
    arrays["probe_sv"] = pre["probes"][1].astype(np.float32)
    arrays["probe_live"] = pre["probes"][2].astype(np.bool_)
    arrays["clean_cut_zw"] = pre["clean_cuts"][0].astype(np.float32)
    arrays["clean_cut_sv"] = pre["clean_cuts"][1].astype(np.float32)
    arrays["clean_cut_live"] = pre["clean_cuts"][2].astype(np.bool_)
    np.savez_compressed(path, **arrays)


def train_verifier_v2(
    mined: dict,
    net: BCWake,
    front: FrontV2,
    dev_split,
    cfg: dict,
    out_dir: Path,
    *,
    dev_feats: dict | None = None,
    device: str = "cuda",
    deadline_monotonic: float | None = None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if dev_feats is None:
        dev_feats = precompute_dev_bcwake_features(net, front, dev_split, cfg, device=device)

    ver = build_verifier(cfg).to(device)
    ema_ver = copy.deepcopy(ver).to(device)
    tcfg = cfg["train"]
    lcfg = cfg["loss"]
    epochs = int(tcfg["epochs"])
    bs = int(tcfg["batch_size"])
    peak_lr = float(tcfg["peak_lr"])
    floor_f = float(tcfg["floor_fraction"])
    warm = int(tcfg["warmup_epochs"])
    ema_d = float(tcfg.get("ema_decay", 0.985))
    mel_noise = float(tcfg.get("mel_noise_std", 0.05))
    emb_noise = float(tcfg.get("emb_noise_std", 0.03))
    review_eps = set(tcfg.get("review_epochs", [5, 10, 15, 20, 30]))

    opt = torch.optim.AdamW(
        ver.parameters(),
        lr=peak_lr / max(1, warm),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )

    mel_t = torch.from_numpy(mined["mel_tail"]).to(device=device, dtype=torch.float32)
    emb_t = torch.from_numpy(mined["emb"]).to(device=device, dtype=torch.float32)
    aux_t = torch.from_numpy(mined["aux"]).to(device=device, dtype=torch.float32)
    zw_t = torch.from_numpy(mined["z_wake"]).to(device=device, dtype=torch.float32)
    y_t = torch.from_numpy(mined["label"]).to(device=device, dtype=torch.long)
    w_t = torch.from_numpy(mined["weight"]).to(device=device, dtype=torch.float32)

    cls_idx = [np.flatnonzero(mined["label"] == c) for c in range(4)]
    rng = np.random.default_rng(seed + 111)
    steps_per_ep = max(40, math.ceil(len(mined["label"]) / bs))
    n_per_cls = bs // 4
    history = []
    reviews = []
    best_rank = None
    best_ep = None

    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"VERIFIER V2 BUDGET STOP before epoch {ep}", flush=True)
            break
        if ep <= warm:
            lr = peak_lr * ep / max(1, warm)
        else:
            frac = (ep - warm) / max(1, epochs - warm)
            lr = peak_lr * (floor_f + (1.0 - floor_f) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr

        ver.train()
        t0 = time.monotonic()
        agg = defaultdict(list)
        for _ in range(steps_per_ep):
            picked = []
            for c in range(4):
                pool = cls_idx[c]
                if len(pool) > 0:
                    picked.append(pool[rng.integers(len(pool), size=n_per_cls)])
            idx = np.concatenate(picked)
            rng.shuffle(idx)
            it = torch.as_tensor(idx, device=device, dtype=torch.long)
            mt = mel_t[it]
            em = emb_t[it]
            if mel_noise > 0:
                mt = mt + torch.randn_like(mt) * mel_noise
            if emb_noise > 0:
                em = em + torch.randn_like(em) * emb_noise
            opt.zero_grad(set_to_none=True)
            logits4 = ver(mt, em, zw_t[it], aux_t[it])
            loss, st = objective_verifier(logits4, y_t[it], w_t[it], lcfg)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite verifier v2 loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ver.parameters(), float(tcfg.get("clip", 2.0)), error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for ep_, p_ in zip(ema_ver.parameters(), ver.parameters(), strict=True):
                    ep_.mul_(ema_d).add_(p_, alpha=1.0 - ema_d)
                for eb_, b_ in zip(ema_ver.buffers(), ver.buffers(), strict=True):
                    eb_.copy_(b_)
            for k, v in st.items():
                agg[k].append(v)

        rec = {"epoch": ep, "seconds": round(time.monotonic() - t0, 2), "lr": lr, "metrics": {k: float(np.mean(v)) for k, v in agg.items()}}
        history.append(rec)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if ep in (1, 5, 10, 15, 20, 30) or ep in review_eps:
            m = rec["metrics"]
            print(f"V2VER EP {ep:02d}/{epochs} ({rec['seconds']:.1f}s) lr={lr:.5f} loss={m['loss']:.3f} ce={m['ce']:.3f} mrg={m['margin']:.3f}", flush=True)

        if ep in review_eps or ep == epochs:
            ck = out_dir / f"ver_epoch_{ep:02d}.pt"
            torch.save({"ver": ver.state_dict(), "ema_ver": ema_ver.state_dict(), "epoch": ep, "config": cfg}, ck)
            ck.with_suffix(".sha256").write_text(digest(ck), encoding="utf-8")
            pre = score_precomputed_dev(dev_feats, copy.deepcopy(ema_ver).eval(), cfg, device=device)
            rep = evaluate_verifier_dev(net, front, copy.deepcopy(ema_ver).eval(), dev_split, cfg, device=device, precomputed=pre)
            (out_dir / f"dev_ver_{ep:02d}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            fa1 = rep["best_imm_fa_le_1"]
            both = rep["best_imm_both_fa1_cuts1"]
            ext1 = rep["best_ext1_fa_le_1"]
            ccuts = rep["details_at_imm_fa1"].get("clean_start_aligned_cuts103")
            print(
                f"V2VER REVIEW ep={ep} oracle={rep['oracle_pre_supp']} | "
                f"IMM FA<=1: {None if not fa1 else (fa1['tau'], fa1['modes'][0]['hits'], fa1['modes'][0]['cuts'], fa1['modes'][0]['ui46'])} | "
                f"clean103={ccuts} | "
                f"IMM BOTH: {None if not both else (both['tau'], both['modes'][0]['hits'], both['modes'][0]['cuts'])} | "
                f"EXT1 FA<=1: {None if not ext1 else (ext1['tau_lo'], ext1['tau_hi'], ext1['modes'][0]['hits'], ext1['modes'][0]['cuts'])}",
                flush=True,
            )
            rk = tuple(fa1["rank"]) if fa1 is not None else (-1,)
            if best_rank is None or rk > best_rank:
                best_rank = rk
                best_ep = ep
                save_dev_scores_npz(pre, out_dir / "ver_v2_dev_scores_best.npz")
            reviews.append({"epoch": ep, "best_imm_fa_le_1": fa1, "best_imm_both_fa1_cuts1": both, "best_ext1_fa_le_1": ext1})

    return reviews, best_ep


__all__ = [
    "VerifV1",
    "build_verifier",
    "load_frozen_stage1",
    "mine_verifier_v2_dataset",
    "precompute_dev_bcwake_features",
    "save_dev_scores_npz",
    "score_precomputed_dev",
    "train_verifier_v2",
]
