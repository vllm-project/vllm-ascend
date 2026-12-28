# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import hashlib
import subprocess
from pathlib import Path


def tracked_csrc_hash(source_root: Path, *, allow_empty: bool = False) -> str:
    """Hash exactly the Git index bytes used by the original build-v2 shell keys."""
    result = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={source_root}",
            "-C",
            str(source_root),
            "ls-files",
            "-s",
            "--",
            "csrc",
            "setup.py",
            "CMakeLists.txt",
            "cmake",
        ],
        check=True,
        capture_output=True,
    )
    manifest = result.stdout
    if not manifest:
        if allow_empty:
            return "adhoc"
        raise ValueError("No tracked csrc inputs found")
    return hashlib.sha256(manifest).hexdigest()


if __name__ == "__main__":
    print(tracked_csrc_hash(Path.cwd()))
