"""Download the official archive in resumable, validated byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import tarfile
import time
from urllib.request import Request, urlopen

from tqdm import tqdm

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SIZE = 2428923189
# tensorflow/datasets: tensorflow_datasets/datasets/speech_commands/checksums.tsv
SHA = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
CHUNK = 32 * 1024**2


def digest(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def download(folder: Path, workers: int = 4) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / URL.split("/")[-1]
    if archive.exists() and digest(archive) == SHA:
        return archive
    temp = archive.with_suffix(".part")
    parts = list(range(0, SIZE, CHUNK))
    if not temp.exists():
        with temp.open("wb") as f:
            f.truncate(SIZE)
    with tqdm(total=SIZE, unit="B", unit_scale=True, desc="Speech Commands v2") as bar:
        def receive(start: int) -> None:
            end = min(start + CHUNK, SIZE) - 1
            length = end - start + 1
            marker = folder / f"{start}.part"
            if marker.is_file():
                with temp.open("rb") as f:
                    f.seek(start)
                    if hashlib.sha256(f.read(length)).hexdigest() == marker.read_text():
                        bar.update(length)
                        return
            request = Request(URL, headers={"Range": f"bytes={start}-{end}"})
            for attempt in range(6):
                try:
                    with urlopen(request, timeout=120) as response:
                        if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                            raise OSError(f"Unexpected range for {start}: {response.headers}")
                        block = response.read(length)
                        if len(block) != length:
                            raise OSError("Incomplete download")
                    with temp.open("r+b") as f:
                        f.seek(start)
                        f.write(block)
                    marker.write_text(hashlib.sha256(block).hexdigest())
                    bar.update(length)
                    return
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(2**attempt)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(receive, parts))
    for start in parts:
        (folder / f"{start}.part").unlink()
    if digest(temp) != SHA:
        raise ValueError("V2 SHA-256 mismatch. Restart to fetch missing or corrupt ranges.")
    temp.replace(archive)
    return archive


def extract(archive: Path, dest: Path) -> None:
    """Only write regular WAVs and dataset documents under a private root."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz") as tar:
        for m in tqdm(tar, total=105870, desc="Extracting"):
            if m.isdir():
                continue
            name = m.name.removeprefix("./")
            if name.endswith(".DS_Store") and m.isfile():
                continue
            if (not m.isfile() or m.size > 16_000_000 or
                    not re.fullmatch(r"LICENSE|(?:[a-z_]+/)?[A-Za-z0-9_-]+[.](?:wav|txt|md)", name)):
                raise ValueError(f"Unsafe or unexpected archive entry: {name!r}")
            target = dest / name
            if target.is_symlink() or not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError(f"Unsafe dataset path: {name}")
            if target.is_file() and target.stat().st_size == m.size:
                with tar.extractfile(m) as data:
                    contents = data.read()
                if target.read_bytes() != contents:
                    target.write_bytes(contents)
                continue
            target.parent.mkdir(exist_ok=True)
            with tar.extractfile(m) as data:
                target.write_bytes(data.read())
    (dest / ".ready").write_text(SHA)


def prepare(root: Path) -> Path:
    dest = root / "v2"
    flag = dest / ".ready"
    if not flag.exists() or flag.read_text() != SHA:
        extract(download(root / "downloads"), dest)
    return dest


if __name__ == "__main__":
    print(prepare(Path("data")))
