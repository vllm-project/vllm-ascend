# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CANN binary caching and the argument/UBUF ABI used by graph launches."""

import ctypes
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.ascendc import kda_verify_runtime as runtime


@pytest.mark.parametrize("compiler_path", ["bin/bisheng", "tools/bisheng_compiler/bin/bisheng"])
def test_find_toolchain_accepts_installed_layouts(tmp_path, monkeypatch, compiler_path):
    home = tmp_path / "cann"
    compiler = home / compiler_path
    header = home / "asc/include/c_api/asc_simd.h"
    linker = home / "tools/bisheng_compiler/bin/ld.lld"
    for path in (compiler, header, linker):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(runtime.envs, "ASCEND_HOME_PATH", str(tmp_path / "missing"))
    monkeypatch.setattr(runtime.shutil, "which", lambda _name: str(compiler))
    assert runtime.find_toolchain() == runtime.Toolchain(home, compiler, linker)


def test_shallow_path_wrapper_without_cann_headers_declines(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.envs, "ASCEND_HOME_PATH", str(tmp_path / "missing"))
    monkeypatch.setattr(runtime.shutil, "which", lambda _name: "/bisheng")
    assert runtime.find_toolchain() is None


def test_binary_cache_changes_with_specialization_and_source(tmp_path, monkeypatch):
    kernels = tmp_path / "kernels"
    kernels.mkdir()
    source = kernels / "kda_verify.asc"
    source.write_text("kernel revision one")
    (kernels / "kda_vector.h").write_text("vector math")
    monkeypatch.setattr(runtime, "__file__", str(tmp_path / "runtime.py"))
    monkeypatch.setattr(runtime.vllm_envs, "VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda _command: b"CANN compiler version")
    commands = []

    def compile_command(command):
        commands.append(command)
        Path(command[command.index("-o") + 1]).write_bytes(b"complete binary")

    monkeypatch.setattr(runtime, "_run_build", compile_command)
    toolchain = runtime.Toolchain(tmp_path, tmp_path / "bisheng", tmp_path / "ld.lld")
    first = runtime.build_binary(toolchain, {"KDA_BATCH": 6})
    assert first.read_bytes() == b"complete binary"
    assert runtime.build_binary(toolchain, {"KDA_BATCH": 6}) == first
    assert len(commands) == 2
    second = runtime.build_binary(toolchain, {"KDA_BATCH": 12})
    source.write_text("kernel revision two")
    third = runtime.build_binary(toolchain, {"KDA_BATCH": 6})
    assert len({first, second, third}) == 3
    assert len(commands) == 6
    assert all("--cce-aicore-only" in command for command in commands[::2])


def test_host_argument_launch_reserves_ubuf_and_uses_current_stream(tmp_path, monkeypatch):
    class Function:
        def __init__(self, callback=lambda *_args: 0):
            self.callback = callback

        def __call__(self, *args):
            return self.callback(*args)

    launches = []

    def launch(_function, blocks, stream, config_ptr, args_ptr, size, _workspace, workspace_size):
        config = ctypes.cast(config_ptr, ctypes.POINTER(runtime._LaunchConfig)).contents
        arguments = ctypes.cast(args_ptr, ctypes.POINTER(runtime._Arguments)).contents
        assert config.count == 1
        assert config.attributes[0].id == runtime.DYNAMIC_UBUF_ATTRIBUTE
        assert config.attributes[0].value.dynamic_ubuf_size == 128 * 1024
        assert size == ctypes.sizeof(runtime._Arguments)
        assert list(arguments.pointers) == list(range(1, 18))
        assert arguments.lower_bound == -5.0 and arguments.null_block == 0
        assert blocks == 36 and stream == 731 and workspace_size == 0
        launches.append(True)
        return 0

    library = SimpleNamespace(
        aclrtBinaryLoadFromFile=Function(),
        aclrtBinaryGetFunction=Function(),
        aclrtLaunchKernelWithHostArgs=Function(launch),
    )
    monkeypatch.setattr(runtime.ctypes, "CDLL", lambda _path: library)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=731))
    executable = runtime.NativeVerifyExecutable(runtime.Toolchain(tmp_path, tmp_path, tmp_path), tmp_path / "x", 36)
    tensors = [SimpleNamespace(data_ptr=lambda pointer=pointer: pointer) for pointer in range(1, 18)]
    executable(*tensors, -5.0, 0)
    assert launches == [True]
    assert ctypes.sizeof(runtime._Attribute) == 20
