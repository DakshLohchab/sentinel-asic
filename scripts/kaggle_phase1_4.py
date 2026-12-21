"""Create a private, self-contained Kaggle notebook from a reviewed allowlist."""

import argparse, base64, gzip, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bundle(stage, owner, dest, source=None):
    assert stage in ("check", "fit", "continue", "precision", "data")
    files = [
        "sentinel/" + n + ".py"
        for n in [
            "__init__",
            "data",
            "download",
            "p11/__init__",
            "p11/bench",
            "p12/__init__",
            "p12/network",
            "p12/scenes",
            "p12/stream",
            "p13/__init__",
            "p13/data",
            "p13/gate",
            "p14/__init__",
            "p14/core",
            "p14/model",
        ]
    ]
    files += [
        "configs/phase1_3.yaml",
        "configs/phase1_4.yaml",
        "results/phase1_3/profile.json",
    ]
    if stage == "check":
        files += ["sentinel/p14/probe.py"]
    else:
        files += [
            "sentinel/p14/" + n + ".py" for n in ["draw", "stream", "train", "mount"]
        ]
        files += ["docs/phase1_4/PROTOCOL.md", "results/phase1_3/partitions.json"]
        if stage == "precision":
            files += ["sentinel/p14/precision.py"]
    payload = {p: (ROOT / p).read_text() for p in files}
    checks = ["validation_list.txt", "testing_list.txt"]
    if stage == "check":
        for w in json.loads(payload["results/phase1_3/profile.json"])["words"]:
            val = set(
                (ROOT / "data/v2/validation_list.txt").read_text().splitlines()
                + (ROOT / "data/v2/testing_list.txt").read_text().splitlines()
            )
            checks.append(
                next(
                    str(p.relative_to(ROOT / "data/v2"))
                    for p in sorted((ROOT / "data/v2" / w).glob("*.wav"))
                    if str(p.relative_to(ROOT / "data/v2")) not in val
                )
            )
    payload["probe_inputs.json"] = json.dumps(
        {
            p: hashlib.sha256((ROOT / "data/v2" / p).read_bytes()).hexdigest()
            for p in checks
        }
    )
    encoded = base64.b64encode(
        gzip.compress(json.dumps(payload).encode(), mtime=0)
    ).decode()
    startup = """import os,sys,tempfile,json,gzip,base64,torch
from pathlib import Path
import subprocess
print("Torch",torch.__version__,"cuda build",torch.version.cuda,"devices",torch.cuda.device_count(),flush=True)
print(subprocess.getoutput("nvidia-smi -L"),flush=True)
assert torch.cuda.is_available(), 'GPU required'
print('CUDA verified', torch.cuda.get_device_name(0), flush=True)
project=Path(tempfile.mkdtemp(prefix='phase14-'))
os.chdir(project)
sys.path.insert(0,str(project))
Path('data/v2').mkdir(parents=True)
for path,body in json.loads(gzip.decompress(base64.b64decode(PAYLOAD))).items():
    f=Path(path)
    assert not f.is_absolute() and '..' not in f.parts
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(body)
""".replace("PAYLOAD", repr(encoded))
    if stage == "check":
        command = "from sentinel.p14.probe import probe\nprobe()"
    else:
        command = (
            "from sentinel.p14.mount import prepare_input\nprepare_input()\nfrom sentinel.p14.train import campaign\ncampaign("
            + repr(stage)
            + ")"
        )
    if stage == "data":
        startup = "\n".join(
            line
            for line in startup.splitlines()
            if not line.startswith(("assert torch.cuda", "print('CUDA verified"))
        )
        command = """from sentinel.p14.mount import prepare_input
prepare_input()
from sentinel.p14.core import parts,digest,WORK
from sentinel.p14.train import signature
roles=parts()
result=dict(splits=digest(WORK/'partitions.json'),roles=sorted(roles),source=signature())
Path('/kaggle/working/mounted.json').write_text(json.dumps(result))
print('Verified sources and partitions',result['splits'],flush=True)"""
    cells = [
        dict(
            cell_type="code",
            execution_count=None,
            metadata={},
            outputs=[],
            source=x.splitlines(True),
        )
        for x in [startup, command]
    ]
    for x in cells:
        compile("".join(x["source"]), "kaggle", "exec")
    title = "Sentinel 14 " + stage.title() + " 7319"
    meta = dict(
        id=owner + "/" + title.lower().replace(" ", "-"),
        title=title,
        code_file="campaign.ipynb",
        language="python",
        kernel_type="notebook",
        is_private=True,
        enable_gpu=True,
        machine_shape="NvidiaTeslaT4",
        docker_image_pinning_type="latest",
        enable_internet=False,
        dataset_sources=["sylkaladin/speech-commands-v2"],
        kernel_sources=[source] if source else [],
    )
    if stage == "data":
        meta.update(
            id=owner + "/sentinel-14-check-7319",
            title="Sentinel 14 Check 7319",
            enable_gpu=False,
        )
        meta.pop("machine_shape")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (dest / "campaign.ipynb").write_text(
        json.dumps(
            dict(
                cells=cells,
                metadata=dict(
                    accelerator="GPU" if stage != "data" else "none",
                    kaggle=dict(
                        isGpuEnabled=stage != "data",
                        isInternetEnabled=False,
                        accelerator="gpu" if stage != "data" else "none",
                        language="python",
                        sourceType="notebook",
                    ),
                    kernelspec=dict(
                        display_name="Python 3", language="python", name="python3"
                    ),
                ),
                nbformat=4,
                nbformat_minor=4,
            )
        )
    )
    print(meta["id"], len(encoded), len(payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("owner")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--source")
    bundle(**vars(parser.parse_args()))
