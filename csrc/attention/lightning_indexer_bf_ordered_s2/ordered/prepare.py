# SPDX-License-Identifier: Apache-2.0
"""Build the ordered BF16 sources from pinned CANN code without touching the FP8 op."""

import fcntl
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OP = HERE.parent
REV = "462dcdcbb7595377d8e365eca16c0d6fa3c395d0"
SOURCE = "lightning_indexer_v2"
PACKAGE = f"{SOURCE}-{REV[:12]}.zip"
DIGEST = "7538aea7b75d1e63b204c8099bb086b2e36e4bda36d6c450fbb2d7ffd49843c2"
PARTS = ("op_host", "op_kernel")


def fetch(directory: Path, archive_path: Path) -> None:
    """Fetch just the pinned operator for the first build. Cache only verified files."""
    src = f"attention/{SOURCE}"
    checkout = directory / "cann"
    checkout.mkdir()
    commands = [
        ["init", "-q"],
        ["remote", "add", "origin", "https://gitcode.com/cann/ops-transformer.git"],
        ["fetch", "-q", "--no-tags", "--depth=1", "--filter=blob:none", "origin", REV],
        ["sparse-checkout", "set", "--no-cone", *(f"/{src}/{part}/" for part in PARTS)],
        ["checkout", "-q", "--detach", REV],
    ]
    for args in commands:
        subprocess.run(["git", *args], cwd=checkout, check=True, timeout=180)
    root = checkout / src
    packed = directory / PACKAGE
    with zipfile.ZipFile(packed, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for part in PARTS:
            for path in sorted((root / part).rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root))
    verified_files(packed)
    packed.replace(archive_path)


def verified_files(archive: Path) -> dict[str, bytes]:
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive) as data:
        if len(data.infolist()) != 47 or sum(x.file_size for x in data.infolist()) > 2**20:
            raise ValueError(f"Unexpected BF16 source archive: {archive}")
        files = {name: data.read(name) for name in sorted(data.namelist())}
    for name, blob in files.items():
        digest.update(name.encode() + b"\0" + hashlib.sha256(blob).digest())
    if digest.hexdigest() != DIGEST:
        raise ValueError(f"Unexpected LightningIndexerV2 source content in {archive}")
    return files


def prepare(directory: Path, archive: Path) -> None:
    if not archive.exists():
        print(f"Fetching CANN {SOURCE} at {REV}. Offline cache: {archive}", flush=True)
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
            fetch(Path(tmp), archive)
    for name, blob in verified_files(archive).items():
        dest = directory / name.replace(SOURCE, OP.name)
        dest.parent.mkdir(exist_ok=True, parents=True)
        text = blob.decode().replace(SOURCE, OP.name).replace("LightningIndexerV2", "LightningIndexerBfOrderedS2")
        # vLLM-Ascend's tiling library does not link the standalone opsbase formatter.
        text = text.replace('#include "op_host/tiling_util.h"', "#include <map>\n#include <sstream>")
        text = text.replace("Ops::Base::ToString", "li_log::Describe")
        dest.write_text("\n".join(line.rstrip() for line in text.splitlines()).rstrip() + "\n")
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-s", "-p1", "-i", HERE / "ordered.patch"],
        cwd=directory,
        check=True,
    )
    for subdir, header in (
        ("op_host", f"{OP.name}_log.h"),
        ("op_kernel/arch35/vf", "quant_lightning_indexer_v2_ordered_topk.h"),
    ):
        (directory / subdir / header).write_bytes((HERE / header).read_bytes())


def main() -> None:
    third_party = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else OP.parents[1] / "third_party"
    # Serialize writes to this checkout. A preseeded dependency cache may be read-only.
    with (OP / ".prepare-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=OP) as tmp:
            root = Path(tmp)
            prepare(root, third_party / "pkg" / PACKAGE)
            # Avoid rewriting identical files or invalidating the incremental build.
            for part in PARTS:
                for src in sorted((root / part).rglob("*")):
                    if not src.is_file():
                        continue
                    dest = OP / src.relative_to(root)
                    if dest.exists() and dest.read_bytes() == src.read_bytes():
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src.replace(dest)


if __name__ == "__main__":
    main()
