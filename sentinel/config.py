"""Project settings. Time constants in the detector are counts of frames."""
from pathlib import Path
import hashlib
import json
import yaml


def settings(mode: str = "full", path: Path = Path("config.yaml")) -> dict:
    c = yaml.safe_load(path.read_text(encoding="utf8"))
    c["run"] = c[mode]
    c["mode"] = mode
    a, d, n = c["audio"], c["detector"], c["noise"]
    if (len(set(a["bins"])) != 16 or min(a["bins"]) <= 0 or max(a["bins"]) >= a["rate"]/2
            or a["frames"] % a["groups"] or not 0 < a["history"] < a["frame"]*a["frames"]
            or a["history"] % a["frame"] or a["frame"] < 4 or a["log_floor"] <= 0):
        raise ValueError("Use 16 distinct sub-Nyquist bins, whole history frames and equal groups")
    if (min(d["startup"], d["release"], d["attack"], d["timeout"], n["period"],
            c["evaluation"]["stride"]) < 1 or n["normalization"] not in ("mean", "median")
            or not 0 < d["alpha"] <= 1 or not 0 < n["beta"] <= 1):
        raise ValueError("Invalid streaming parameters")
    if c["train"]["hidden"] != 16:
        raise ValueError("Phase 1 uses the validated architecture width of 16")
    return c


def fingerprint(*items: object) -> str:
    """Content key for caches, independent of file timestamps."""
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:16]
