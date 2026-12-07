# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile and launch the Ascend 950 Verify kernel with the CANN C API.

No TileLang/Triton compiler or launcher is used here. Binaries are built before
ACLGraph capture and cached under vLLM's existing cache root. Loaded binaries
belong to a worker/layout and stay alive as long as its captured graphs do.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from vllm import envs as vllm_envs

from vllm_ascend import envs

DYNAMIC_UBUF_ATTRIBUTE = 2
DYNAMIC_UBUF_BYTES = 128 * 1024
KERNEL_POINTER_COUNT = 17
KERNEL_ARCH = "dav-3510"
CUBE_CORE_ATTRIBUTE = 102


@dataclass(frozen=True)
class Toolchain:
    home: Path
    compiler: Path
    linker: Path


def find_toolchain() -> Toolchain | None:
    home = Path(envs.ASCEND_HOME_PATH or "/usr/local/Ascend/ascend-toolkit/latest").resolve()
    compiler = home / "bin/bisheng"
    if not compiler.is_file():
        executable = shutil.which("bisheng")
        if executable is None:
            return None
        compiler = Path(executable).resolve()
    # CANN layouts include both bin/bisheng wrappers and a compiler under
    # tools/bisheng_compiler/bin. PATH can also contain a shallow wrapper;
    # inspect candidate roots instead of assuming a fixed parent depth.
    for candidate in dict.fromkeys((home, *compiler.parents)):
        if not (candidate / "asc/include/c_api/asc_simd.h").is_file():
            continue
        linker = candidate / "tools/bisheng_compiler/bin/ld.lld"
        if not linker.is_file():
            linker = compiler.with_name("ld.lld")
        if linker.is_file():
            return Toolchain(candidate, compiler, linker)
    return None


def get_cube_core_count(device: torch.device) -> int:
    toolchain = find_toolchain()
    if toolchain is None:
        raise RuntimeError("KDA Verify requires the Ascend 950 CANN C API toolchain")
    library = ctypes.CDLL(str(toolchain.home / "lib64/libascendcl.so"))
    library.aclrtGetDeviceInfo.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    count = ctypes.c_int64()
    error = library.aclrtGetDeviceInfo(device.index, CUBE_CORE_ATTRIBUTE, ctypes.byref(count))
    if error or count.value <= 0:
        raise RuntimeError(f"Cannot query Cube core count for {device}: ACL error {error}")
    return count.value


def build_binary(toolchain: Toolchain, spec: dict[str, int]) -> Path:
    source_root = Path(__file__).parent / "kernels"
    sources = sorted(source_root.iterdir())
    version = subprocess.check_output([str(toolchain.compiler), "--version"])
    digest = hashlib.sha256(version + str(toolchain.home).encode() + json.dumps(spec, sort_keys=True).encode())
    for source in sources:
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    cache = Path(vllm_envs.VLLM_CACHE_ROOT) / "ascendc" / "kda_verify" / digest.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / "kernel.aibin"
    if binary.is_file():
        return binary
    # Separate temporary objects and atomically publish a complete binary, so
    # local ranks compiling the same key never observe a partial cache entry.
    with tempfile.TemporaryDirectory(dir=cache) as build_dir:
        obj = Path(build_dir) / "kernel.o"
        output = Path(build_dir) / "kernel.aibin"
        command = [
            str(toolchain.compiler),
            "-O2",
            "-fPIC",
            "-std=c++20",
            f"--npu-arch={KERNEL_ARCH}",
            "-mllvm",
            "-cce-aicore-dcpreload-args=false",
            f"-I{toolchain.home / 'asc/include'}",
            f"-I{toolchain.home / 'include'}",
            *[f"-D{name}={value}" for name, value in sorted(spec.items())],
            "--cce-aicore-only",
            str(source_root / "kda_verify.asc"),
            "-o",
            str(obj),
        ]
        _run_build(command)
        _run_build(
            [
                str(toolchain.linker),
                "-m",
                "aicorelinux",
                "-Ttext",
                "0",
                "--no-mmap-output-file",
                str(obj),
                "-o",
                str(output),
            ]
        )
        os.replace(output, binary)
    return binary


def _run_build(command: list[str]) -> None:
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Ascend C Verify compilation failed ({result.returncode}):\n{result.stdout}")


class _AttributeValue(ctypes.Union):
    # aclrtLaunchAttributeValue is a 16-byte, 4-byte-aligned C union.
    _fields_ = [("dynamic_ubuf_size", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 4)]


class _Attribute(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("value", _AttributeValue)]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [("attributes", ctypes.POINTER(_Attribute)), ("count", ctypes.c_size_t)]


class _Arguments(ctypes.Structure):
    _fields_ = [
        ("pointers", ctypes.c_void_p * KERNEL_POINTER_COUNT),
        ("lower_bound", ctypes.c_float),
        ("null_block", ctypes.c_int),
    ]


class NativeVerifyExecutable:
    """Worker-owned binary and immutable launch descriptors.

    The worker retains these objects through graph replay. In particular, do
    not unload the binary from __del__: graph nodes can still reference it as
    Python tears down a worker. The runtime releases it with the NPU context.
    Arguments are per-call host storage copied by WithHostArgs before return.
    """

    def __init__(self, toolchain: Toolchain, binary: Path, blocks: int):
        self.library = ctypes.CDLL(str(toolchain.home / "lib64/libascendcl.so"))
        self.library.aclrtBinaryLoadFromFile.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.library.aclrtBinaryGetFunction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.library.aclrtLaunchKernelWithHostArgs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(_LaunchConfig),
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self.binary = ctypes.c_void_p()
        self.function = ctypes.c_void_p()
        self.blocks = blocks
        self._check(self.library.aclrtBinaryLoadFromFile(str(binary).encode(), None, ctypes.byref(self.binary)))
        self._check(self.library.aclrtBinaryGetFunction(self.binary, b"kda_native_verify", ctypes.byref(self.function)))
        # A5 C API kernels require explicit dynamic UBUF reservation. Omitting
        # it can hang the Cube/Vector rendezvous despite a successful launch.
        self.attribute = _Attribute(DYNAMIC_UBUF_ATTRIBUTE, _AttributeValue(dynamic_ubuf_size=DYNAMIC_UBUF_BYTES))
        self.config = _LaunchConfig(ctypes.pointer(self.attribute), 1)

    @staticmethod
    def _check(error: int) -> None:
        if error:
            raise RuntimeError(f"Ascend C Verify ACL runtime error {error}")

    def __call__(self, *args) -> None:
        tensors, lower_bound, null_block = args[:-2], args[-2], args[-1]
        arguments = _Arguments(
            (ctypes.c_void_p * KERNEL_POINTER_COUNT)(*(tensor.data_ptr() for tensor in tensors)),
            lower_bound,
            null_block,
        )
        self._check(
            self.library.aclrtLaunchKernelWithHostArgs(
                self.function,
                self.blocks,
                torch.npu.current_stream().npu_stream,
                ctypes.byref(self.config),
                ctypes.byref(arguments),
                ctypes.sizeof(arguments),
                None,
                0,
            )
        )
