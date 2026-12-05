# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify the FlashMLA artifacts in an installed package or in a built A5 wheel."""

import argparse
from pathlib import Path
from zipfile import ZipFile

REQUIRED_FILES = (
    "_flashmla_C.so",
    "include/flashmla_kv/LICENSE",
    "include/flashmla_kv/FLASHMLA-LICENSE",
    "include/flashmla_kv/common.py",
    "include/flashmla_kv/cache_common.py",
    "include/flashmla_kv/asc/kv_quant.py",
    "include/flashmla_kv/asc/store_kv_cache.py",
    "include/flashmla_kv/asc/load_paged_kv_cache.py",
)


def verify_wheel(wheel: Path, require_projection_cache: bool = False) -> None:
    with ZipFile(wheel) as archive:
        members = set(archive.namelist())
        missing = [name for name in REQUIRED_FILES if f"vllm_ascend/{name}" not in members]
        if missing:
            raise RuntimeError(f"FlashMLA artifacts missing from {wheel}: {', '.join(missing)}")
        root = "vllm_ascend/third_party"
        if not any(name.startswith(f"{root}/deep_gemm/_C") and name.endswith(".so") for name in members):
            raise RuntimeError(f"Bundled DeepGEMM extension missing from {wheel}")
        if require_projection_cache:
            for kernel, minimum in (("bf16_gemm", 1), ("fp8_gemm", 1), ("v41f_wv_o_proj", 16)):
                prefix = f"{root}/flashmla_projection_cache/cache/{kernel}."
                count = sum(name.startswith(prefix) and name.endswith("/.committed") for name in members)
                if count < minimum:
                    raise RuntimeError(
                        f"FlashMLA projection cache for {kernel} has {count}/{minimum} binaries in {wheel}"
                    )
    print(f"Verified FlashMLA artifacts in {wheel}")


def verify_install() -> None:
    import torch_npu  # noqa: F401 -- import the torch_npu libraries before loading FlashMLA

    from vllm_ascend.third_party import flashmla

    root = flashmla.LIBRARY_PATH.parent
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise RuntimeError(f"FlashMLA artifacts missing from {root}: {', '.join(missing)}")
    if not flashmla.is_flashmla_available():
        raise RuntimeError(f"FlashMLA is unavailable: {flashmla.UNAVAILABLE_REASON}")
    print(f"Verified FlashMLA extension at {flashmla.LIBRARY_PATH}")
    for name in flashmla.OPERATOR_NAMES:
        print(f"  flash_mla::{name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Check a wheel without loading NPU libraries")
    parser.add_argument("--require-projection-cache", action="store_true", help="Require precompiled GEMM wheel data")
    options = parser.parse_args()
    if options.wheel:
        verify_wheel(options.wheel, options.require_projection_cache)
    else:
        if options.require_projection_cache:
            parser.error("--require-projection-cache requires --wheel")
        verify_install()
