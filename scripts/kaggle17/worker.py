"""One guarded FP32 trajectory. All paths are private to the Kaggle session."""

import gc
import json
import math
from pathlib import Path
from time import perf_counter as clock

import torch

from sentinel.p17.scenes import CFG
from sentinel.p17.train import signature

from .diagnostics import environment, flush, run, summary
from .recovery import MANIFESTS, PIN, carry_forward, discover, prepare, require
from .review import finish, plain


def dataset_root():
    paths = [
        Path("/kaggle/input/datasets/sylkaladin/speech-commands-v2"),
        Path("/kaggle/input/speech-commands-v2"),
    ]
    choices = {
        p.resolve()
        for p in paths
        if all(
            (p / f).exists()
            for f in (
                "validation_list.txt",
                "testing_list.txt",
                "marvin",
                "_background_noise_",
            )
        )
    }
    if not choices:
        choices = {
            p.parent.resolve()
            for p in Path("/kaggle/input").rglob("validation_list.txt")
            if all(
                (p.parent / f).exists()
                for f in ("testing_list.txt", "marvin", "_background_noise_")
            )
        }
    require(len(choices) == 1, "Attach one original Speech Commands V2 dataset")
    return choices.pop()


def blockers(report):
    if report.get("status") not in ("complete", "complete_with_findings"):
        return ["Incomplete GPU preflight"]
    a = report["alignment"]
    s = report["scope"]
    tests = [
        (
            report["signature"] == PIN and report["manifests"] == MANIFESTS,
            "Source or data mismatch",
        ),
        (
            s["denied"] == 0 and s["overlap"] == 0 and s["unique_wavs"] == 90245,
            "Audio scope or speaker overlap",
        ),
        (report["checkpoint"]["exact"], "Checkpoint replay mismatch"),
        (report["backward"]["all_gradients_finite"], "Nonfinite gradients"),
        (
            report["disposable_directory_deleted"] and report["retained_updates"] == 0,
            "Preflight state retained",
        ),
        (
            a["prefix_feature_delta"] == 0 and a["causal_eval_within_logit_tolerance"],
            "Causal inference mismatch",
        ),
        (a["cross_device_wake_within_1e_4"], "CPU versus CUDA wake mismatch"),
    ]
    return [reason for valid, reason in tests if not valid]


def perform_preflight(DEST):
    r = {"status": "starting", "stage": "CUDA", "full_training_started": False}
    flush(DEST, r)
    try:
        torch.set_num_threads(2)
        r["environment"] = environment("cuda")
        print(json.dumps(r["environment"], indent=2))
        require(r["environment"]["cuda_available"], "Enable a Kaggle GPU accelerator")
        r["stage"] = "dataset mount"
        data = dataset_root()
        run(data, DEST, r)
        summary(r, DEST)
        return data, r
    except Exception as exc:
        r.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:500])
        flush(DEST, r)
        raise
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def run_training(work, hours, fresh, staging, started):
    STATUS = work / "SENTINEL_1_7_status.json"
    FIT = work / "sentinel17_fit"
    EVALUATION = work / "SENTINEL_1_7_evaluation"
    from torch.optim.optimizer import register_optimizer_step_post_hook

    from sentinel.p17.train import fit

    state = {
        "signature": PIN,
        "mode": "train",
        "state": "starting",
        "train_updates": 0,
        "fit_invocations": 0,
    }

    def record(stage, **fields):
        state.update(state=stage, **fields)
        flush(STATUS, state)

    record("preflight")
    try:
        require(PIN == signature(), "Source signature mismatch")
        require(math.isfinite(hours) and hours > 0, "Supply a positive session budget")
        record("finding_checkpoint")
        path = discover([work.parent.parent, Path("/kaggle/input")], fresh)
        resume = None
        done = 0
        if path is not None:
            resume, info = prepare(path, staging)
            done = info["updates"]
            record("resume_verified", recovery=info, train_updates=done)
            print(
                f"VERIFIED · epoch {info['epoch']} · {done} saved updates · source {path}",
                flush=True,
            )
            print(
                "Earlier reviews will be carried forward. The original files are read-only.",
                flush=True,
            )
        else:
            print(
                "FRESH START explicitly enabled. No previous state found.", flush=True
            )
        if done == CFG["epochs"] * CFG["steps"]:
            raise ValueError(
                "Training is already finished. Preserve the original fit for review."
            )
        record("preflight")
        data, report = perform_preflight(work / "SENTINEL_1_7_preflight.json")
        problems = blockers(report)
        if problems:
            raise ValueError("Preflight blocked training. " + " | ".join(problems))
        print("Preflight completed. Temporary optimizer state discarded.", flush=True)
        print("Preflight findings", report["findings"] or "none", flush=True)
        print(
            "Step 2 of 3 · Preparing the fixed fit. The trainer checks its remaining time before any update.",
            flush=True,
        )
        budget = hours - (clock() - started) / 3600
        require(
            budget > 0,
            "The session budget expired during checks. No new fit was started.",
        )
        record(
            "fit_requested",
            train_updates=done,
            fit_invocations=1,
            hours_after_preflight=budget,
        )

        def record_update(optimizer, args, kwargs):
            nonlocal done
            done += 1
            step_count = CFG["steps"]
            epoch = (done - 1) // step_count + 1
            batch = (done - 1) % step_count + 1
            state["train_updates"] = done
            if batch in (1, step_count) or (epoch == 1 and batch % 30 == 0):
                record("training", epoch=epoch, batch=batch)
                print(
                    f"TRAINING · epoch {epoch:02d}/{CFG['epochs']} · batch {batch:03d}/{step_count} · optimizer updates {done}",
                    flush=True,
                )
            if batch == step_count and epoch in CFG["review"]:
                record("evaluating", review_epoch=epoch)
                print(
                    f"EVALUATION · epoch {epoch} · scoring all development conditions. This stage can take several minutes.",
                    flush=True,
                )

        # Only real AdamW updates inside this fit reach this hook. The trainer
        # and all model, loss, schedule and selection code remain byte-identical.
        observer = register_optimizer_step_post_hook(record_update)
        try:
            decision = fit(data, FIT, authorized=True, hours=budget, resume=resume)
        finally:
            observer.remove()
            if path is not None and FIT.is_dir():
                carry_forward(path, FIT)
        require(
            done == CFG["epochs"] * CFG["steps"], "Unexpected number of optimizer steps"
        )
        record("development_replay")
        print(
            "Step 3 of 3 · Training finished. Checking all 678 saved threshold rows and the selected checkpoint.",
            flush=True,
        )
        result, candidate = finish([FIT], EVALUATION)
        require(plain(decision) == result, "Fit and replay decisions disagree")
        record(
            "development_passed" if candidate else "development_failed",
            decision=result,
            candidate=candidate,
        )
    except Exception as exc:  # noqa: BLE001 - record the failing stage and traceback
        import traceback

        record(
            "blocked",
            stopped_during=state["state"],
            error_type=type(exc).__name__,
            error=str(exc)[:800],
        )
        print(
            "STOPPED during", state["stopped_during"], "·", state["error"], flush=True
        )
        traceback.print_exc()
