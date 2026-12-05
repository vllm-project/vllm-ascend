# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the FlashMLA Ascend operators into one shared library for CMake.

This mirrors the Ascend branch of FlashMLA's ``setup.py`` at the pinned revision: the
stable-dispatcher definitions in ``csrc/api`` and the AscendC kernel instantiations are
compiled with CMake's C++ compiler and ``bisheng`` respectively. A shared
library, ``_flashmla_C.so``, registers ``torch.ops.flash_mla::*``.
Dense (CUDA-only) kernels, the ``flash_mla`` Python package, tests
and docs of the upstream project are intentionally left out.

Usage: ``python cmake/external_projects/flashmla_build.py <FlashMLA source dir> <build dir> <host C++ compiler>``
"""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_CANN_HOME = "/usr/local/Ascend/ascend-toolkit/latest"
# FlashMLA ships AscendC kernels for the Ascend 950 (A5) family only.
NPU_ARCH = "dav-3510"
OUTPUT_NAME = "_flashmla_C.so"
# PyTorch stable ABI (STABLE_TORCH_LIBRARY) target version, i.e. PyTorch >= 2.10.
TORCH_TARGET_VERSION = "0x020a000000000000"
# Kernel instantiations take minutes and gigabytes of memory each: bound the parallelism unless
# the build environment asks for a different number through MAX_JOBS.
DEFAULT_MAX_JOBS = 8

# Host translation units: schema registration, the sparse and fused entry points, and the
# torch_npu stream bridge. Dense kernels (dense_fwd.cpp / dense_bwd.cpp) are CUDA-only.
HOST_SOURCES = (
    "csrc/api/api.cpp",
    "csrc/api/sparse_prefill.cpp",
    "csrc/api/sparse_decode.cpp",
    "csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp",
    "csrc/api/ascend_stream.cpp",
)
# Explicit AscendC template instantiations of the sparse kernel, kept for h{64,128} x
# {prefill, decode} x {fp8, fp4} x {sink, nosink} x {plain, nonorm, norm}.
KERNEL_SOURCES_GLOB = "csrc/ascend_kernels/prefill/sparse/instantiations/*.asc"


def cann_home() -> Path:
    home = Path(os.environ.get("ASCEND_HOME_PATH", DEFAULT_CANN_HOME))
    if not home.is_dir():
        raise RuntimeError(
            f"Ascend toolkit not found at '{home}'. Set ASCEND_HOME_PATH to the root of the CANN "
            "installation (FlashMLA needs CANN >= 9.2 for bisheng and the AscendC headers)."
        )
    return home


def bisheng() -> str:
    compiler = shutil.which("bisheng")
    if compiler is None:
        raise RuntimeError("`bisheng` was not found on PATH; it ships with CANN >= 9.2 (source set_env.sh).")
    return compiler


def include_flags(source: Path, cann: Path, torch_npu_home: Path) -> list[str]:
    from torch.utils.cpp_extension import include_paths

    include_dirs = [
        source / "csrc",
        source / "csrc" / "3rdparty" / "kerutils" / "include",
        *include_paths(),
        torch_npu_home / "include",
        cann / "aarch64-linux" / "include",
        cann / "aarch64-linux" / "asc" / "include",
    ]
    # `-isystem` suppresses warnings from third-party headers.
    return [flag for directory in include_dirs for flag in ("-isystem", str(directory))]


def common_compile_flags(cxx11_abi: bool) -> list[str]:
    return [
        "-fPIC",  # the objects end up in a shared library
        f"-DTORCH_TARGET_VERSION={TORCH_TARGET_VERSION}",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(cxx11_abi)}",
        "-Ofast",
        "-std=c++20",
        "-DFLASH_MLA_IS_BUILD_ON_ASCEND",
    ]


def device_compile_flags() -> list[str]:
    return [
        f"--npu-arch={NPU_ARCH}",
        "-mllvm",
        "-enable-hiipu-vf-loop-unroll",
        "--cce-res-usage",
        # Otherwise some `__simd_callee__` are incorrectly marked as unneeded and not emitted.
        "-Wno-unneeded-internal-declaration",
        "-Wno-microsoft-template",
        "-Wno-deprecated-declarations",
        # Disable argument preload at the beginning of kernels to avoid a hardware bug.
        "-mllvm",
        "-cce-aicore-dcpreload-args=false",
        # Fail instead of silently reserving UB for vector-function spills.
        "--cce-disable-vf-stack-reserved-ubuf",
    ]


def link_flags(cann: Path, torch_lib: Path, torch_npu_lib: Path) -> list[str]:
    cann_lib = cann / "aarch64-linux" / "lib64"
    runtime = cann_lib / "libascendc_runtime.a"
    if not runtime.is_file():
        raise RuntimeError(f"AscendC runtime library not found: {runtime}")
    return [
        str(runtime),
        f"-L{torch_lib}",
        f"-L{torch_npu_lib}",
        f"-L{cann_lib}",
        "-ltorch_npu",
        "-lascendcl",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
    ]


def run_command(command: list[str], cwd: Path) -> None:
    result = subprocess.run(command, cwd=cwd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(command)}")


def build(source: Path, build_dir: Path, host_compiler: str) -> None:
    import torch
    import torch_npu

    cann = cann_home()
    compiler = bisheng()
    torch_home = Path(torch.__file__).resolve().parent
    torch_npu_home = Path(torch_npu.__file__).resolve().parent
    include = include_flags(source, cann, torch_npu_home)
    common = common_compile_flags(torch.compiled_with_cxx11_abi())

    kernel_sources = sorted(source.glob(KERNEL_SOURCES_GLOB))
    if not kernel_sources:
        raise RuntimeError(f"No Ascend kernel instantiations found under {source / KERNEL_SOURCES_GLOB}")
    sources = [*(source / path for path in HOST_SOURCES), *kernel_sources]
    missing = [path for path in sources if not path.is_file()]
    if missing:
        raise RuntimeError(f"FlashMLA sources not found: {', '.join(str(path) for path in missing)}")

    # Mirror the layout of the upstream build: <build>/obj/<relative source path>.o. bisheng drops
    # its `kernel_meta` output next to the working directory, so every command runs in the build
    # directory instead of the source tree.
    obj_dir = build_dir / "obj"
    objects = [obj_dir / path.relative_to(source).with_suffix(".o") for path in sources]
    for obj in objects:
        obj.parent.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    jobs = int(os.environ.get("MAX_JOBS", DEFAULT_MAX_JOBS))
    print(f"Compiling {len(sources)} FlashMLA translation units with {jobs} parallel jobs", flush=True)
    failures = []
    # Host files use the same C++ toolchain as vLLM Ascend. In particular,
    # Bisheng's device-only concept overrides can break GCC 12 host headers.
    host_command = [host_compiler, *common]
    device_command = [compiler, *common, *device_compile_flags()]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(
                run_command,
                [*(device_command if src.suffix == ".asc" else host_command), *include, "-c", str(src), "-o", str(obj)],
                build_dir,
            )
            for src, obj in zip(sources, objects, strict=True)
        ]
        for future in as_completed(futures):
            try:
                future.result()
            except RuntimeError as error:
                failures.append(str(error))
    if failures:
        raise RuntimeError(f"{len(failures)} FlashMLA translation units failed to compile:\n" + "\n".join(failures))

    output = build_dir / OUTPUT_NAME
    link = link_flags(cann, torch_home / "lib", torch_npu_home / "lib")
    print(f"Linking {output}")
    run_command([compiler, "-shared", *(str(obj) for obj in objects), *link, "-o", str(output)], build_dir)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3])
