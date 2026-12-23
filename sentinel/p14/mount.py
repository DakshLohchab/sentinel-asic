"""Verify mounted V2 bytes against the original manifest before using them."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, os, shutil
from sentinel.data import partition
from sentinel.download import SHA, digest
from sentinel.p11.bench import reserve


def prepare_input():
    root = next(Path("/kaggle/input").rglob("validation_list.txt")).parent
    dst = Path("data/v2")
    for p, h in json.loads(Path("probe_inputs.json").read_text()).items():
        assert digest(root / p) == h, p
    table = partition(root)
    table["role"] = reserve(table)
    assert len(table) == 105829
    split = json.loads(Path("results/phase1_3/partitions.json").read_text())
    paths = []
    for role, df in table.groupby("role"):
        assert (
            hashlib.sha256("\n".join(sorted(df.path)).encode()).hexdigest()
            == split[role]["files_sha"]
        )
        for k, v in split[role].get("noise", {}).items():
            assert digest(root / "_background_noise_" / (k + ".wav")) == v["sha"]
        if role != "unused":
            for i in [0, 1]:
                paths.extend(df.path[df.label == i].tolist())
    manifest = hashlib.sha256()

    def read(name):
        body = (root / name).read_bytes()
        p = dst / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(body)
        return (name + hashlib.sha256(body).hexdigest()).encode()

    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, h in enumerate(pool.map(read, paths)):
            manifest.update(h)
            if i % 20000 == 0:
                print("Verified V2", i, flush=True)
    assert (
        manifest.hexdigest()
        == "1ea6b2b6ade1231915c8903f18d0971a47cd5aec0f50c04ada8c490070b76904"
    )
    # Preserve unused paths for partition enumeration. Never load their waveforms.
    for name in table.path[table.role == "unused"]:
        (dst / name).symlink_to(root / name)
    for name in ["validation_list.txt", "testing_list.txt", "_background_noise_"]:
        (dst / name).symlink_to(root / name, target_is_directory=name.startswith("_"))
    (dst / ".ready").write_text(SHA)
    print(
        "Verified waveform manifest",
        manifest.hexdigest(),
        "scratch free",
        shutil.disk_usage(dst).free,
        flush=True,
    )
