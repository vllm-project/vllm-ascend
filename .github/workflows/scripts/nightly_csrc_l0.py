# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Record a Nightly image's native outputs and verify them before reuse by a PR."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sysconfig
import tempfile
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from prepare_csrc_l1_restore import _tracked_csrc_hash

MANIFEST = ".nightly-csrc-l0.json"
NATIVE_DIRS = ("_cann_ops_custom", "lib", "include")
ROOT = Path("/vllm-workspace/vllm-ascend")


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def source_prefix(source: Path, soc: str, toolchain_image: str = "") -> str:
    # L1 can validate individual entries without an index. L0 cannot.
    csrc_hash = _tracked_csrc_hash(source)
    if csrc_hash == "adhoc":
        raise ValueError("No tracked csrc inputs found")
    # Use the engine's exact source + runtime prefix, never the broader L1 compatibility prefix.
    keys = subprocess.check_output(
        [
            "python3",
            str(source / "csrc/scripts/build_cache.py"),
            "snapshot-key",
            f"--architecture={platform.machine()}",
            f"--soc-version={soc}",
            f"--toolchain-image={toolchain_image}",
            f"--csrc-hash={csrc_hash}",
            "--unique-suffix=l0",
        ],
        text=True,
    ).splitlines()
    if len(keys) != 3 or not all(keys):
        raise ValueError("Invalid snapshot-key response")
    return keys[1]


def identity(source: Path, soc: str) -> dict:
    prefix = source_prefix(source, soc)
    packages = {}
    for name in ("torch", "torch-npu"):
        dist = distribution(name)
        record = dist.read_text("RECORD")
        if not record:
            raise ValueError(f"Missing {name} installation record")
        packages[name] = [dist.version, hashlib.sha256(record.encode()).hexdigest()]
    configs = ("pyproject.toml", "vllm_ascend/envs.py", "requirements.txt", "requirements-nightly.txt", "packages.txt")
    compilers = ("CC", "CXX", "C_COMPILER", "CXX_COMPILER")
    flags = ("SOC_VERSION", "CMAKE_BUILD_TYPE", "CFLAGS", "CXXFLAGS", "LDFLAGS", "VLLM_ASCEND_ENABLE_BATCH_MEMCPY")
    return {
        "source": prefix,
        "abi": sysconfig.get_config_var("SOABI"),
        "packages": packages,
        "config": {f: digest(source / f) for f in configs if (source / f).is_file()},
        "env": {k: os.environ.get(k, "") for k in compilers + flags},
    }


def outputs(package: Path) -> list[Path]:
    paths = sorted(package.glob("*.so")) + [package / d for d in NATIVE_DIRS if (package / d).exists()]
    if package.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("Unexpected top-level link")
    return paths


def inventory(package: Path) -> dict:
    files = {}
    for item in outputs(package):
        for path in item.rglob("*") if item.is_dir() else [item]:
            if path.is_symlink():
                if path.readlink().is_absolute() or not path.resolve(strict=True).is_relative_to(package.resolve()):
                    raise ValueError("External link in native outputs")
                files[str(path.relative_to(package))] = {"link": str(path.readlink())}
            elif path.is_file():
                files[str(path.relative_to(package))] = digest(path)
    required = ["vllm_ascend_C*.so", "_cann_ops_custom/vendors/*/op_api/lib/libcust_opapi.so"]
    if not os.environ["SOC_VERSION"].lower().startswith("ascend950"):
        required.append("*vllm_ascend_kernels*.so")
    for pattern in required:
        if not any(p.is_file() and p.stat().st_size for p in package.glob(pattern)):
            raise ValueError(f"Missing native library: {pattern}")
    return files


def record(source: Path) -> None:
    data = {"identity": identity(source, os.environ["SOC_VERSION"]), "files": inventory(source / "vllm_ascend")}
    (source / MANIFEST).write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


def restore(source: Path, soc: str) -> None:
    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    if manifest["identity"] != identity(source, soc):
        raise ValueError("Source or runtime changed")
    dest = source / "vllm_ascend"
    if dest.is_symlink() or not dest.is_dir():
        raise ValueError("Invalid destination")
    # Stage on the checkout filesystem so a failed copy leaves the source build clean.
    with tempfile.TemporaryDirectory(dir=source) as tmp:
        staging = Path(tmp) / "native"
        staging.mkdir()
        for item in outputs(ROOT / "vllm_ascend"):
            if item.is_dir():
                shutil.copytree(item, staging / item.name, symlinks=True)
            else:
                shutil.copy2(item, staging / item.name)
        if inventory(staging) != manifest["files"]:
            raise ValueError("Native artifact checksum mismatch")
        with ExitStack() as rollback:
            for item in staging.iterdir():
                target = dest / item.name
                if target.is_symlink() or target.is_file():
                    raise ValueError(f"Existing output {target}")
                if target.exists():
                    # A fresh checkout contains _cann_ops_custom/.gitkeep.
                    if item.name != "_cann_ops_custom" or any(p.name != ".gitkeep" for p in target.iterdir()):
                        raise ValueError(f"Non-empty output {target}")
                    placeholder = target.rename(Path(tmp) / "placeholder")
                    rollback.callback(placeholder.rename, target)
                item.rename(target)
                rollback.callback(target.rename, item)
            rollback.pop_all()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("record", "restore"))
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--soc")
    args = parser.parse_args()
    source = args.source.resolve()
    if args.operation == "record":
        record(source)
        return
    if not args.soc:
        parser.error("restore requires --soc")
    try:
        restore(source, args.soc)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        PackageNotFoundError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"::notice::Nightly L0 miss ({exc}), falling back to L1")
        return
    print("Nightly L0 hit, verified native artifacts")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print("hit=true", file=output)


if __name__ == "__main__":
    main()
