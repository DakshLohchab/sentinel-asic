"""Bounded diagnostics for the recovery notebook."""

import builtins
import gc
import io
import json
import math
import os
import platform
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

import numpy as np
import torch

from .recovery import PIN as SIGNATURE

TICKS = list(range(16384, 49153, 2048))


def check(ok, why):
    if not ok:
        raise ValueError(why)


def flush(dest, report):
    text = json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.item())
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(text + "\n")
    tmp.replace(dest)


def environment(device):
    x = {
        "signature": SIGNATURE,
        "device": device,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads(),
        "logical_cpus": os.cpu_count(),
        "gpu_count": torch.cuda.device_count(),
    }
    if device == "cuda" and x["cuda_available"]:
        torch.cuda.set_device(0)
        x.update(cudnn=torch.backends.cudnn.version(), active_device=0, devices=[])
        for i in range(x["gpu_count"]):
            p = torch.cuda.get_device_properties(i)
            x["devices"].append(
                {
                    "name": p.name,
                    "total_bytes": p.total_memory,
                    "capability": [p.major, p.minor],
                    "multiprocessors": p.multi_processor_count,
                }
            )
        x["initial_free_bytes"], x["initial_total_bytes"] = torch.cuda.mem_get_info()
        try:
            x["smi"] = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.total,memory.free",
                    "--format=csv",
                ],
                text=True,
                timeout=15,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            x["smi"] = None
        x["cuda_smoke"] = float(
            torch.arange(10, device=device, dtype=torch.float32).square().sum()
        )
        check(x["cuda_smoke"] == 285, "CUDA arithmetic failed")
    return x


@contextmanager
def audio_scope(root, report):
    """Use official split lists for routing only. Deny every unapproved WAV open."""
    import threading

    from sentinel.data import partition
    from sentinel.download import digest
    from sentinel.p11.bench import reserve
    from sentinel.p17.scenes import CFG

    table = partition(root)
    table["role"] = reserve(table)
    spec = Path("results/phase1_3/partitions.json")
    check(digest(spec) == CFG["splits"], "partition spec")
    ref = json.loads(spec.read_text())
    choices = {}
    speakers = {}
    import hashlib

    for role in ("train", "dev"):
        df = table[table.role == role]
        names = set(df.path)
        check(
            hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
            == ref[role]["files_sha"],
            "role names",
        )
        speakers[role] = {Path(n).stem.split("_nohash_")[0] for n in names}
        choices.update({str(root / n): role for n in names})
        choices.update(
            {
                str(root / "_background_noise_" / (n + ".wav")): role + "_noise"
                for n in ref[role]["noise"]
            }
        )
        report[role] = {
            "speech": len(names),
            "speakers": len(speakers[role]),
            "marvin": sum(n.startswith("marvin/") for n in names),
            "background_sources": len(ref[role]["noise"]),
        }
    report.update(
        overlap=len(speakers["train"] & speakers["dev"]),
        metadata_entries=len(table),
        speaker_max_roles=int(table.groupby("speaker").role.nunique().max()),
    )
    check(
        report["overlap"] == 0 and report["speaker_max_roles"] == 1, "speaker leakage"
    )
    counts = Counter()
    opened = set()
    lock = threading.Lock()

    def gate(original):
        def guarded(path, *args, **kwargs):
            if not isinstance(path, int) and os.fsdecode(path).lower().endswith(".wav"):
                key = os.path.abspath(os.fsdecode(path))
                role = choices.get(key)
                with lock:
                    counts[role or "denied"] += 1
                    if role is None or os.path.islink(key):
                        raise PermissionError("WAV outside allowed scope")
                    opened.add(key)
            return original(path, *args, **kwargs)

        return guarded

    with (
        patch.object(io, "open", gate(io.open)),
        patch.object(builtins, "open", gate(builtins.open)),
    ):
        try:
            yield
        finally:
            report.update(
                wav_opens=dict(counts), unique_wavs=len(opened), denied=counts["denied"]
            )


def verify_labels(train):
    from sentinel.p11.bench import bounds
    from sentinel.p14.core import TARGET, WORDS
    from sentinel.p17.loss import TIMES, labels
    from sentinel.p17.scenes import CFG, CONTEXTS, KINDS, Draw

    check(TIMES.tolist() == TICKS, "tick mismatch")
    rng = Draw(train, CFG["seed"])
    stats = Counter()
    combinations = set()
    removed = []
    kept = []
    remaining_tail = []
    worst_snr = 0.0
    pair_ids = set()
    for _ in range(8):
        b = rng.batch()
        y = labels(b)
        check(
            len(b) == 64
            and all(s.scene == "other" for s in b[32:56])
            and all(s.scene in ("ambient", "silence") for s in b[56:]),
            "composition",
        )
        r = 0
        aux = []
        for i, s in enumerate(b):
            check(
                s.pcm.shape == (49152,) and np.max(np.abs(s.pcm)) <= 0.981, "PCM range"
            )
            check(
                bool(s.ends) == (i < 16) and bool(s.cuts) == (16 <= i < 32),
                "target type",
            )
            if s.auxiliary is not None:
                tick, cls = s.auxiliary
                if s.ends:
                    a, bound = bounds(train.read(s.targets[0], 16000))
                    end = s.ends[0]
                    start = end - bound + a
                    check(cls == TARGET, "auxiliary MARVIN")
                else:
                    start, end, path = s.competitors[0]
                    check(
                        cls == WORDS.index(path.split("/")[0]), "auxiliary competitor"
                    )
                check(
                    TICKS[tick] - 14592 <= start < end <= TICKS[tick] <= end + 4096,
                    "auxiliary alignment",
                )
                aux.append((i, tick, cls))
            for start, stop, path in s.competitors:
                check(
                    0 <= start < stop <= 36864 and not path.startswith("marvin/"),
                    "competitor",
                )
                remaining_tail.append(49152 - stop)
            for db in s.measured:
                worst_snr = max(worst_snr, abs(db - float(s.snr)))
            ends = sorted(s.ends)
            pools = [[] for e in ends]
            for j, t in enumerate(TICKS):
                eligible = [
                    (t - e, e, k) for k, e in enumerate(ends) if e <= t <= e + 4096
                ]
                negative = all(t < e - 2048 or t > e + 8192 for e in ends)
                check(
                    negative == bool(y.negative[i, j]), "shoulder or negative mismatch"
                )
                if eligible:
                    pools[min(eligible)[2]].append(j)
                stats[
                    "positive" if eligible else ("negative" if negative else "ignored")
                ] += 1
            for pool in pools:
                check(
                    pool
                    and y.rows[r] == i
                    and pool == np.flatnonzero(y.events[r]).tolist(),
                    "event ownership",
                )
                r += 1
            if i >= 16:
                continue
            c = b[i + 16]
            check(
                s.pair not in pair_ids
                and c.pair == s.pair
                and c.targets == s.targets
                and c.gain == s.gain
                and c.competitors == s.competitors
                and (c.snr, c.context, c.scene) == (s.snr, s.context, s.scene)
                and np.array_equal(c.removed, s.removed)
                and not np.array_equal(c.pcm, s.pcm),
                "twin",
            )
            pair_ids.add(s.pair)
            combinations.add((s.scene, s.context))
            if s.context == "speech":
                check(any(a == ends[-1] for a, _, _ in c.competitors), "speech splice")
                check(
                    np.array_equal(c.pcm[ends[-1] :], s.pcm[ends[-1] :]), "speech tail"
                )
            check(np.array_equal(c.pcm[ends[-1] :], c.removed[ends[-1] :]), "cut tail")
            for m, e, path in zip(c.cuts, s.ends, s.targets, strict=True):
                a, end = bounds(train.read(path, 16000))
                n = m["removed"]
                q = m["remaining"]
                check(
                    path.startswith("marvin/")
                    and m["end"] == e
                    and 1600 <= n <= 4000
                    and q == end - a - n
                    and q >= 1600
                    and m["onset"] == e - q,
                    "cut geometry",
                )
                # A matched prefix moves right by n samples. Undo the shared
                # background and compare before the terminal 80-sample fade.
                left = e - q
                twin = c.pcm[left : e - 80] - c.removed[left : e - 80]
                original = (
                    s.pcm[left - n : e - 80 - n] - s.removed[left - n : e - 80 - n]
                )
                if len(ends) > 1:
                    # Lead-in or natural tail of the other target can overlap.
                    removed.append(n)
                    kept.append(q)
                    continue
                stats["isolated_prefix_checks"] += 1
                check(
                    np.max(np.abs(twin - original)) <= 2.1 / 32768 and np.any(twin),
                    "paired prefix PCM",
                )
                removed.append(n)
                kept.append(q)
        check(r == len(y.rows) and y.auxiliary == aux, "label count")
        stats.update(events=r, auxiliary=len(aux), streams=len(b))
    check(
        len(combinations) == len(KINDS) * len(CONTEXTS) and worst_snr <= 0.25,
        "coverage or SNR",
    )
    check(
        not any(v for k, v in rng.count.items() if k.endswith("_post_samples")),
        "clipping",
    )
    return dict(
        stats,
        pairs=len(pair_ids),
        kind_context_combinations=len(combinations),
        removed_samples=[min(removed), max(removed)],
        min_retained_samples=min(kept),
        min_competitor_tail=min(remaining_tail),
        max_snr_error_db=worst_snr,
    )


def errors(a, b):
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()
    if torch.is_tensor(b):
        b = b.detach().cpu().numpy()
    check(
        a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
        "shape or nonfinite values",
    )
    delta = np.abs(a.astype(np.float64) - b)
    return {
        "n": delta.size,
        "max": float(delta.max()),
        "mean": float(delta.mean()),
        "p99": float(np.quantile(delta, 0.99)),
        "above_1e_4": int((delta > 1e-4).sum()),
    }


@torch.no_grad()
def alignment(t, batch):
    from sentinel.p17.model import activity, dense, stream
    from sentinel.p17.train import samples
    from sentinel.p17.verify import parity

    net = t.net.eval()
    front = t.front
    raw = samples(batch, t.device)
    feat = front(raw)
    z, aux = net(feat[:, None], auxiliary=True)
    check(
        feat.shape == (64, 184, 32)
        and z.shape == (64, 17)
        and aux.shape == (64, 17, 36),
        "graph shape",
    )
    cpu_net = deepcopy(net).cpu().eval()
    cpu_front = deepcopy(front).cpu()
    cpu_feat = cpu_front(samples(batch, "cpu"))
    cz, ca = cpu_net(cpu_feat[:, None], auxiliary=True)
    cross = {
        "features": errors(cpu_feat, feat),
        "logits": errors(cz, z),
        "auxiliary": errors(ca, aux),
    }
    # Feature errors are reported in normalized units. The protocol sets an
    # absolute 1e-4 limit for wake logits, no separate feature pass threshold.
    ids = [0, 1, 16, 32, 56, 57]
    f_max = window_max = dense_max = sparse_max = 0.0
    sparse_count = 0
    diagnostics = []
    for j, tick in enumerate(TICKS):
        windows = torch.from_numpy(
            np.stack([batch[k].pcm[tick - 14592 : tick] for k in ids])
        ).to(t.device)
        wf = front(windows)
        expected = feat[ids, j * 8 : j * 8 + 56]
        f_max = max(f_max, errors(wf, expected)["max"])
        window_max = max(window_max, errors(net(wf[:, None])[:, 0], z[ids, j])["max"])
    for i in ids:
        x = batch[i].pcm
        ref = dense(net, front, [x])
        dense_max = max(dense_max, errors(ref, z[i])["max"])
        diagnostics.append(parity(net, front, x))
        live = activity([x])
        rows = stream(net, front, [x], live)
        cpu_rows = stream(cpu_net, cpu_front, [x], live)
        check(
            [(r.index, r.cold) for r in rows] == [(r.index, r.cold) for r in cpu_rows],
            "cache schedule",
        )
        for a, b in zip(rows, cpu_rows, strict=True):
            sparse_count += 1
            sparse_max = max(sparse_max, abs(a.score - b.score))
    check(sparse_count > 0, "inactive sparse probe")
    # Only the suffix strictly after the first five readouts is changed.
    altered = raw.clone()
    altered[:, TICKS[4] - 1792 :] = 0.0
    alt = front(altered)
    before = errors(feat[:, :88], alt[:, :88])["max"]
    eval_delta = errors(z[:, :5], net(alt[:, None])[:, :5])["max"]
    train_delta = errors(
        deepcopy(net).train()(feat[:, None])[:, :5],
        deepcopy(net).train()(alt[:, None])[:, :5],
    )["max"]
    return {
        "cross_device": cross,
        "sparse_cross_max": sparse_max,
        "sparse_active_ticks": sparse_count,
        "ticks": TICKS,
        "fft_samples": 512,
        "hop": 256,
        "pcm_offset": 1792,
        "window_samples": 14592,
        "features_shape": list(feat.shape),
        "logits_shape": list(z.shape),
        "auxiliary_shape": list(aux.shape),
        "isolated_window_feature_max": f_max,
        "isolated_window_logit_max": window_max,
        "batch_vs_dense_max": dense_max,
        "g4b": diagnostics,
        "prefix_feature_delta": before,
        "prefix_eval_logit_delta": eval_delta,
        "prefix_train_bn_delta": train_delta,
        "causal_eval_within_logit_tolerance": max(window_max, dense_max, eval_delta)
        <= 1e-4,
        "cross_device_wake_within_1e_4": max(cross["logits"]["max"], sparse_max)
        <= 1e-4,
        "train_mode_strict_prefix_invariance": bool(train_delta == 0.0),
    }


def objective_probe(t, b):
    from sentinel.p17.loss import labels, objective
    from sentinel.p17.train import samples

    with torch.no_grad():
        z, a = deepcopy(t.net).train()(
            t.front(samples(b, t.device))[:, None], auxiliary=True
        )
        y = labels(b)
        loss, counts = objective(z, a, y)
        z = z.cpu().double().numpy()
        a = a.cpu().double().numpy()
        check(np.isfinite(z).all() and np.isfinite(a).all(), "nonfinite forward")
        pos = np.mean(
            [
                np.logaddexp(0.0, -z[i, p].max())
                for i, p in zip(y.rows, y.events, strict=True)
            ]
        )
        costs = [
            np.logaddexp(0.0, row[mask])
            for row, mask in zip(z, y.negative, strict=True)
            if mask.any()
        ]
        neg = np.mean([(k.mean() + k.max()) / 2 for k in costs])
        ce = np.mean(
            [np.logaddexp.reduce(a[i, j]) - a[i, j, k] for i, j, k in y.auxiliary]
        )
        ref = float(pos + neg + 0.25 * ce)
        error = abs(float(loss) - ref)
        check(math.isfinite(ref) and error <= 1e-5, "loss decomposition")
        return dict(
            counts,
            positive=pos,
            negative=neg,
            auxiliary_ce=ce,
            loss=float(loss),
            independent_fp64=ref,
            absolute_difference=error,
        )


def same(x, y):
    if torch.is_tensor(x):
        return torch.equal(x, y)
    if type(x) != type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def sync():
    torch.cuda.synchronize()


def timed(fn, *args, **kwargs):
    sync()
    start = clock()
    value = fn(*args, **kwargs)
    sync()
    return value, clock() - start


def gradient_probe(t):
    # Align the dry timing sample with the pinned production preflight.
    t.draw.batch()
    first = t.step(update=False)
    times = []
    losses = []
    norms = []
    for _ in range(6):
        loss, sec = timed(t.step, update=False)
        times.append(sec)
        losses.append(loss)
        grads = [p.grad for p in t.net.parameters() if p.requires_grad]
        check(all(g is not None for g in grads), "missing gradients")
        norm = float(torch.stack([g.detach().norm() for g in grads]).norm())
        check(
            math.isfinite(norm) and 0 < norm <= 5.0001, "invalid clipped gradient norm"
        )
        norms.append(norm)
    check(t.updates == 0 and not t.opt.state, "dry step changed optimizer")
    return {
        "warmup_loss": first,
        "dry_losses": losses,
        "gradient_tensors": len(grads),
        "grad_norms_after_clip": norms,
        "all_gradients_finite": True,
        "dry_seconds": times,
        "mean_seconds": float(np.mean(times)),
        "median_seconds": float(np.median(times)),
    }


def restart_probe(t, tmp, original):
    from sentinel.p17.train import Trainer

    def read(p):
        return torch.load(p, map_location="cpu", weights_only=True)

    def record(obj, name):
        p = tmp / (name + ".pt")
        obj.save(p)
        return p

    t.restore(original)
    # Two throwaway AdamW transitions, then one replay, never an epoch.
    first, first_s = timed(t.step, update=True)
    path, save_s = timed(record, t, "after_one")
    snapshot = read(path)
    check(
        snapshot["updates"] == 1 and len(snapshot["opt"]["state"]) > 0,
        "missing optimizer state",
    )
    second, second_s = timed(t.step, update=True)
    expected = read(record(t, "reference"))
    u, restore_s = timed(Trainer, t.draw.train, t.device, resume=path)
    roundtrip = read(record(u, "restored"))
    restored = {k: same(snapshot[k], roundtrip[k]) for k in snapshot}
    replay, replay_s = timed(u.step, update=True)
    actual = read(record(u, "replay"))
    replayed = {k: same(expected[k], actual[k]) for k in expected}
    size = path.stat().st_size
    with path.open("r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 1]))
    try:
        u.restore(path)
    except ValueError as e:
        corrupt = str(e) == "checkpoint digest"
    else:
        corrupt = False
    t.restore(original)
    t.opt.zero_grad(set_to_none=True)
    reset = same(read(original), read(record(t, "reset")))
    return {
        "first_loss": first,
        "second_loss": second,
        "replayed_loss": replay,
        "checkpoint_bytes": size,
        "first_step_s": first_s,
        "second_step_s": second_s,
        "replay_s": replay_s,
        "save_s": save_s,
        "restore_s": restore_s,
        "serialized_state_exact": restored,
        "replay_state_exact": replayed,
        "replay_loss_exact": second == replay,
        "rejected_corruption": corrupt,
        "initial_state_restored": reset,
        "exact": all(restored.values())
        and all(replayed.values())
        and second == replay
        and corrupt
        and reset,
    }


def eval_probe(t, dev):
    """Time inference and decoder workload only. No ranking, tuning or retained scores."""
    from sentinel.p13.data import scene
    from sentinel.p17.budget import estimate
    from sentinel.p17.evaluate import NEG, PRIMARY, collect, controls, emit, isolated
    from sentinel.p17.scenes import CFG
    from sentinel.p17.verify import parity

    net = t.net.eval()
    front = t.front
    cost = estimate(net)
    times = {}
    streams = {}
    for c, removed in [(c, False) for c in PRIMARY + NEG + ("0", "-5")] + [
        (c, True) for c in PRIMARY
    ]:
        name = c + ("_removed" if removed else "")
        print("Timing development forward pass", name, flush=True)
        v, times[name] = timed(collect, net, front, dev, c, cost, removed=removed)
        if c in PRIMARY + NEG and not removed:
            streams[c] = v
    (values, masks, meta), times["fragment_controls"] = timed(controls, net, front, dev)
    check(values.shape == masks.shape == (721, 16), "development controls")
    groups = {}
    for row in meta:
        if row["context"] != "legacy":
            info = row["meta"]
            key = (row["path"], row["context"])
            groups.setdefault(key, {})[row["kind"]] = info
    check(
        len(groups) == 309
        and all(
            set(g) == {"full", "cut"}
            and g["full"] == g["cut"]
            and 1600 <= g["cut"]["cut_samples"] <= 4000
            for g in groups.values()
        ),
        "development pairs",
    )
    empty = {p for (p, c), g in groups.items() if not g["cut"]["remaining"]}
    check(len(empty) == 1, "development empty-prefix count")
    _, times["isolated_aux"] = timed(isolated, net, front, dev)
    checks = {}
    for c in ("clean", "10", "W3"):

        def check_minute(c=c):
            x = next(scene(dev, "marvin", "dev", c, 1 if c == "W3" else None))[0]
            return parity(net, front, x)

        checks[c], times["parity_" + c] = timed(check_minute)

    # Benchmark the real decoder at the fixed sweep settings without computing
    # detection rates or selecting a cutoff on random weights.
    def decode_only():
        lo, hi, step = CFG["grid"]
        calls = 0
        for h in np.arange(lo, hi + 2 * step, step):
            for v in streams.values():
                for active, _, _ in v["schedules"]:
                    emit(v["z"], active, float(h) if h <= hi else np.inf)
                    calls += 1
        return calls

    calls, times["decoder_only_including_jit"] = timed(decode_only)
    return {
        "components_s": times,
        "measured_components_s": sum(times.values()),
        "decoder_calls": calls,
        "minute_parity": checks,
        "control_shape": list(values.shape),
        "matched_contexts": len(groups),
        "empty_prefix_sources": len(empty),
    }


def projection(r):
    from sentinel.p17.scenes import CFG

    dry = r["backward"]["mean_seconds"]
    p = r["checkpoint"]
    steps = CFG["epochs"] * CFG["steps"]
    checks = CFG["epochs"] // CFG["checkpoint_every"]
    reviews = len(CFG["review"])
    fit_s = steps * (p["second_step_s"] + p["replay_s"]) / 2
    dev_s = reviews * r["development"]["measured_components_s"]
    writing = checks * p["save_s"]
    startup = r["data_seconds"] + r["init_seconds"] + 7 * dry
    return {
        "steps": steps,
        "reviews": reviews,
        "checkpoints": checks,
        "dry_extrapolation_hours": steps * dry / 3600,
        "tentative_train_hours": fit_s / 3600,
        "three_dev_passes_hours": dev_s / 3600,
        "checkpoint_seconds": writing,
        "approx_startup_seconds": startup,
        "indicative_total_hours": (startup + fit_s + dev_s + writing) / 3600,
        "frozen_initial_time_guard_hours": (1.5 * steps * dry + 600 * reviews) / 3600,
        "caveats": "Two timings of the same post-warmup update. Development excludes matching, ranking, detailed reports and serialization. The initial time guard is separate. Cache state, I/O, JIT and load vary. No quota check or execution approval implied.",
    }


def run(root, dest, r):
    from sentinel.p17.budget import estimate
    from sentinel.p17.scenes import CFG, Draw, partitions, verify_audio
    from sentinel.p17.train import Trainer, signature

    check(
        torch.cuda.is_available() and r["environment"]["device"] == "cuda",
        "requires CUDA",
    )
    check(signature() == SIGNATURE, "source or config changed")
    start = clock()
    r.update(
        signature=SIGNATURE,
        status="in_progress",
        scope={},
        memory={},
        full_training_started=False,
    )

    def begin(stage):
        r["stage"] = stage
        flush(dest, r)
        print("\n▶", stage, flush=True)
        sync()
        torch.cuda.reset_peak_memory_stats()

    def end():
        sync()
        stage = r["stage"]
        free, total = torch.cuda.mem_get_info()
        stats = {
            "allocated_peak_bytes": torch.cuda.max_memory_allocated(),
            "reserved_peak_bytes": torch.cuda.max_memory_reserved(),
            "free_at_end_bytes": free,
            "total_bytes": total,
        }
        r["memory"][stage] = stats
        r["peak_allocated_mib"] = (
            max(v["allocated_peak_bytes"] for v in r["memory"].values()) / 2**20
        )
        r["peak_reserved_mib"] = (
            max(v["reserved_peak_bytes"] for v in r["memory"].values()) / 2**20
        )
        flush(dest, r)
        print(
            "Completed",
            stage,
            "· peak allocated %.1f MiB" % (stats["allocated_peak_bytes"] / 2**20),
            flush=True,
        )

    begin("V2 integrity and speaker routing")
    with audio_scope(root, r["scope"]):
        parts = partitions(root, dev=True)
        check(set(parts) == {"train", "dev"}, "disallowed split")
        r["manifests"] = verify_audio(parts)
        r["data_seconds"] = clock() - start
        print("Verified speech manifests", r["manifests"], flush=True)
        end()
        begin("Labels and matched PCM fragments")
        r["labels"] = verify_labels(parts["train"])
        print(r["labels"])
        end()
        begin("Initialization and training-only normalization")
        t, r["init_seconds"] = timed(Trainer, parts["train"], "cuda")
        check(
            max(estimate(t.net)[k]["cycles"] for k in ("cold", "warm"))
            <= CFG["cycles"],
            "cycle budget",
        )
        check(
            bool(torch.isfinite(t.front.mean).all())
            and bool((t.front.std > 0).all())
            and bool(torch.isfinite(t.front.std).all()),
            "normalization",
        )
        end()
        with tempfile.TemporaryDirectory(
            prefix="sentinel-disposable-", dir="/tmp"
        ) as work:
            tmp = Path(work)
            initial = tmp / "initial.pt"
            t.save(initial)
            try:
                begin("CPU versus GPU and causal alignment")
                b = Draw(parts["train"], CFG["seed"]).batch()
                r["alignment"] = alignment(t, b)
                print(r["alignment"]["cross_device"])
                end()
                begin("Forward and independent loss")
                r["forward"] = objective_probe(t, b)
                print(r["forward"])
                end()
                begin("Synchronized dry backward steps")
                r["backward"] = gradient_probe(t)
                print(r["backward"])
                end()
                begin("Disposable AdamW and checkpoint replay")
                r["checkpoint"] = restart_probe(t, tmp, initial)
                print("Exact round trip and replay", r["checkpoint"]["exact"])
                end()
            finally:
                t.restore(initial)
                t.opt.zero_grad(set_to_none=True)
                check(t.updates == 0 and not t.opt.state, "optimizer reset failed")
        r.update(
            disposable_directory_deleted=not tmp.exists(), retained_updates=t.updates
        )
        gc.collect()
        begin("Development workload timing on restored initial state")
        r["development"] = eval_probe(t, parts["dev"])
        r["projection"] = projection(r)
        end()
    a = r["alignment"]
    flags = []
    if not r["checkpoint"]["exact"]:
        flags.append("checkpoint or resume discrepancy")
    if (
        not a["causal_eval_within_logit_tolerance"]
        or not a["cross_device_wake_within_1e_4"]
    ):
        flags.append("wake discrepancy above 1e-4")
    if a["prefix_feature_delta"] != 0 or a["isolated_window_feature_max"] > 1e-4:
        flags.append("inspect within-device feature differences")
    if a["cross_device"]["features"]["above_1e_4"]:
        flags.append("inspect normalized feature tails above 1e-4 (diagnostic only)")
    if not a["train_mode_strict_prefix_invariance"]:
        flags.append("training-mode batch statistics couple time positions")
    check(
        r["scope"]["denied"] == 0 and r["scope"]["unique_wavs"] == 90245,
        "audio access audit",
    )
    check(r["disposable_directory_deleted"] and r["retained_updates"] == 0, "cleanup")
    r.update(
        status="complete_with_findings" if flags else "complete",
        stage="stopped",
        findings=flags,
        elapsed_s=clock() - start,
    )
    flush(dest, r)
    return r


def summary(r, dest):

    e, s, a, p = (r[k] for k in ("environment", "scope", "alignment", "projection"))
    q = r["checkpoint"]
    f = r["forward"]
    b = r["backward"]
    l = r["labels"]
    c = a["cross_device"]
    d = r["development"]
    g = e["devices"][0]
    issues = (
        "\n".join("- " + desc for desc in r["findings"])
        or "No diagnostic flags were raised."
    )
    body = f"""# SENTINEL 1.7 · GPU preflight

**{r["status"]}** · `{SIGNATURE[:12]}` · {r["elapsed_s"] / 60:.1f} minutes elapsed

| Check | Observation |
| --- | --- |
| 1 · CUDA | {g["name"]} on device 0 of {e["gpu_count"]} · CUDA {e["cuda"]} · PyTorch {e["torch"]} · {e["initial_free_bytes"] / 2**30:.2f} GiB initially free of {g["total_bytes"] / 2**30:.2f} GiB |
| 2 · Speech Commands V2 | {s["metadata_entries"]:,} speech names routed. Train and development waveform manifests and four background checksums match. |
| 3 · Speakers | {s["train"]["speakers"]:,} training and {s["dev"]["speakers"]} development speakers · {s["overlap"]} shared · {s["denied"]} out-of-scope WAV attempts |
| 4 · CPU versus CUDA | Maximum absolute difference of {c["features"]["max"]:.3g} in normalized Mel features, {c["logits"]["max"]:.3g} in wake logits and {a["sparse_cross_max"]:.3g} at sparse ticks |
| 5 · Events and fragments | {l["events"]} events, {l["pairs"]} pairs, {l["isolated_prefix_checks"]} single-target PCM comparisons, {d["matched_contexts"]} paired development contexts and {d["empty_prefix_sources"]} source with an empty prefix |
| 6 · Training path | First diagnostic loss {f["loss"]:.7f} · FP64 difference {f["absolute_difference"]:.2g} · finite gradients for {b["gradient_tensors"]} parameter tensors across six timed dry batches |
| 7 · CUDA memory | {r["peak_allocated_mib"]:.1f} MiB peak allocated · {r["peak_reserved_mib"]:.1f} MiB peak reserved by PyTorch on device 0 |
| 8 · Estimated time | {p["tentative_train_hours"]:.2f} h for {p["steps"]:,} steps · {p["three_dev_passes_hours"]:.2f} h for measured parts of three development passes · {p["indicative_total_hours"]:.2f} h including startup and checkpoints |
| 9 · Restart | Exact serialized round trip and next-step replay = {q["exact"]} · corruption rejected = {q["rejected_corruption"]} · updates retained = {r["retained_updates"]} |
| 10 · Causal alignment | 17 ticks from sample 16,384 in steps of 2,048. Maximum window feature error {a["isolated_window_feature_max"]:.3g} and wake error {a["isolated_window_logit_max"]:.3g}. |

## Findings to review

{issues}

Changing audio after sample 24,576 changed earlier features by {a["prefix_feature_delta"]:.3g}, frozen inference logits by {a["prefix_eval_logit_delta"]:.3g} and training-mode logits by {a["prefix_train_bn_delta"]:.3g}. Training batch normalization pools across samples and time. Aligned windows alone cannot establish prefix invariance in training mode.

The six dry batches averaged {b["mean_seconds"]:.4f} s. The frozen trainer's initial time guard projects {p["frozen_initial_time_guard_hours"]:.2f} h. {p["caveats"]}

The memory readings include diagnostic copies and exclude CUDA context and other processes. See the JSON for individual stage peaks, array error distributions, timing samples, manifest hashes and restart fields.

**Preflight snapshot.** This report covers only disposable checks. The separate status file records any subsequent training and development decision.
"""
    (dest.with_suffix(".md")).write_text(body)
    print(
        "Diagnostic runtime estimate in hours",
        round(p["indicative_total_hours"], 2),
        flush=True,
    )
