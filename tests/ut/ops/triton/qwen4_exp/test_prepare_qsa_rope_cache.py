# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the fused QSA RoPE cache gather wrapper."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp import prepare_qsa_rope_cache


class _NpuDevice:
    type = "npu"

    def __eq__(self, other: object) -> bool:
        return getattr(other, "type", None) == "npu"

    def __hash__(self) -> int:
        return hash("npu")


_NPU_DEVICE = _NpuDevice()


class _NpuTensor(torch.Tensor):
    @property
    def device(self) -> Any:
        return _NPU_DEVICE


def _npu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_subclass(_NpuTensor)


def _npu_empty(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return _npu(torch.empty(shape, dtype=dtype))


class _FakeKernel:
    def __init__(self) -> None:
        self.grids: list[tuple[int, ...]] = []
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __getitem__(self, grid: tuple[int, ...]):
        self.grids.append(grid)

        def launch(*args: Any, **kwargs: Any) -> None:
            self.calls.append((args, kwargs))

        return launch


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch) -> _FakeKernel:
    kernel = _FakeKernel()
    monkeypatch.setattr(prepare_qsa_rope_cache, "HAS_TRITON", True)
    monkeypatch.setattr(prepare_qsa_rope_cache, "_prepare_qsa_rope_cache_kernel", kernel)
    monkeypatch.setattr(
        prepare_qsa_rope_cache,
        "triton",
        SimpleNamespace(next_power_of_2=lambda value: 1 << (value - 1).bit_length()),
    )
    return kernel


@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_one_dimensional_positions_launch_packed_rows(launch: _FakeKernel, position_dtype: torch.dtype) -> None:
    positions = _npu(torch.tensor([1, -2, 5], dtype=position_dtype))
    cache = _npu(torch.arange(16 * 12, dtype=torch.float32).reshape(16, 12)[:, :8])
    output = _npu_empty(3, 8)

    assert prepare_qsa_rope_cache.prepare_qsa_rope_cache_npu(positions, cache, output)

    assert launch.grids == [(3,)]
    assert len(launch.calls) == 1
    args, kwargs = launch.calls[0]
    assert args[0] is positions
    assert args[1] is cache
    assert args[2] is output
    assert args[3] is output
    assert args[4] is output
    assert args[5] == 0
    assert args[6] == positions.stride(-1)
    assert args[7] == cache.stride(0) == 12
    assert args[8] == 16
    assert args[9] == 3
    assert kwargs == {
        "HALF_WIDTH": 4,
        "HAS_MROPE": False,
        "WRITE_SPLIT_OUTPUT": False,
        "BLOCK": 4,
        "num_warps": 1,
    }


def test_mrope_positions_launch_with_split_outputs(launch: _FakeKernel) -> None:
    positions = _npu(torch.zeros((3, 10), dtype=torch.int64)[:, ::2])
    cache = _npu(torch.arange(32 * 8, dtype=torch.float32).reshape(32, 8))
    output = _npu_empty(3, 5, 8)
    cos_output = _npu_empty(3, 5, 4)
    sin_output = _npu_empty(3, 5, 4)

    assert prepare_qsa_rope_cache.prepare_qsa_rope_cache_npu(
        positions,
        cache,
        output,
        cos_output,
        sin_output,
    )

    assert launch.grids == [(15,)]
    args, kwargs = launch.calls[0]
    assert args[0] is positions
    assert args[1] is cache
    assert args[2] is output
    assert args[3] is cos_output
    assert args[4] is sin_output
    assert args[5] == positions.stride(0) == 10
    assert args[6] == positions.stride(1) == 2
    assert args[7] == cache.stride(0) == 8
    assert args[8] == 32
    assert args[9] == 5
    assert kwargs == {
        "HALF_WIDTH": 4,
        "HAS_MROPE": True,
        "WRITE_SPLIT_OUTPUT": True,
        "BLOCK": 4,
        "num_warps": 1,
    }


@pytest.mark.parametrize("ndim2", [False, True])
def test_empty_positions_return_true_without_launch(launch: _FakeKernel, ndim2: bool) -> None:
    positions = _npu_empty(3, 0, dtype=torch.int64) if ndim2 else _npu_empty(0, dtype=torch.int64)
    cache = _npu_empty(16, 8)
    output = _npu_empty(3, 0, 8) if ndim2 else _npu_empty(0, 8)

    assert prepare_qsa_rope_cache.prepare_qsa_rope_cache_npu(positions, cache, output) is True
    assert launch.grids == []
    assert launch.calls == []


def test_empty_positions_still_validate_contract(launch: _FakeKernel) -> None:
    positions = _npu_empty(0, dtype=torch.int64)
    cache = _npu_empty(16, 8)
    output = _npu_empty(1, 8)

    assert prepare_qsa_rope_cache.prepare_qsa_rope_cache_npu(positions, cache, output) is False
    assert launch.calls == []


@pytest.mark.parametrize(
    "case",
    [
        "no_triton",
        "cpu_positions",
        "positions_2d_rows",
        "positions_3d",
        "positions_float",
        "cache_empty",
        "cache_odd_width",
        "cache_strided_width",
        "cache_dtype_mismatch",
        "output_shape",
        "output_strided",
        "output_cpu",
        "split_partial",
        "split_shape",
        "split_strided",
        "split_dtype",
        "split_cpu",
    ],
)
def test_unsupported_contracts_fall_back(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    kernel = _FakeKernel()
    monkeypatch.setattr(prepare_qsa_rope_cache, "HAS_TRITON", case != "no_triton")
    monkeypatch.setattr(prepare_qsa_rope_cache, "_prepare_qsa_rope_cache_kernel", kernel)
    monkeypatch.setattr(
        prepare_qsa_rope_cache,
        "triton",
        SimpleNamespace(next_power_of_2=lambda value: 1 << (value - 1).bit_length()),
    )
    positions = _npu(torch.tensor([1, -2, 5], dtype=torch.int64))
    cache = _npu(torch.zeros((16, 8), dtype=torch.float32))
    output = _npu_empty(3, 8)
    cos_output = None
    sin_output = None
    if case == "cpu_positions":
        positions = torch.tensor([1, -2, 5], dtype=torch.int64)
    elif case == "positions_2d_rows":
        positions = _npu(torch.zeros((2, 3), dtype=torch.int64))
    elif case == "positions_3d":
        positions = _npu(torch.zeros((1, 3, 5), dtype=torch.int64))
    elif case == "positions_float":
        positions = _npu(torch.zeros(3, dtype=torch.float32))
    elif case == "cache_empty":
        cache = _npu_empty(0, 8)
    elif case == "cache_odd_width":
        cache = _npu_empty(16, 7)
    elif case == "cache_strided_width":
        cache = _npu(torch.zeros((16, 16), dtype=torch.float32)[:, ::2])
    elif case == "cache_dtype_mismatch":
        output = _npu_empty(3, 8, dtype=torch.bfloat16)
    elif case == "output_shape":
        output = _npu_empty(3, 6)
    elif case == "output_strided":
        output = _npu(torch.zeros((3, 16), dtype=torch.float32)[:, ::2])
    elif case == "output_cpu":
        output = torch.empty((3, 8), dtype=torch.float32)
    elif case == "split_partial":
        cos_output = _npu_empty(3, 4)
    elif case == "split_shape":
        cos_output = _npu_empty(3, 3)
        sin_output = _npu_empty(3, 4)
    elif case == "split_strided":
        cos_output = _npu(torch.zeros((3, 8), dtype=torch.float32)[:, ::2])
        sin_output = _npu_empty(3, 4)
    elif case == "split_dtype":
        cos_output = _npu_empty(3, 4, dtype=torch.bfloat16)
        sin_output = _npu_empty(3, 4)
    elif case == "split_cpu":
        cos_output = torch.empty((3, 4), dtype=torch.float32)
        sin_output = _npu_empty(3, 4)

    assert (
        prepare_qsa_rope_cache.prepare_qsa_rope_cache_npu(
            positions,
            cache,
            output,
            cos_output,
            sin_output,
        )
        is False
    )
    assert kernel.grids == []
    assert kernel.calls == []


class _Value(np.ndarray):
    def to(self, dtype, bitcast=False):
        return (self.view(dtype) if bitcast else self.astype(dtype)).view(_Value)


def _value(value):
    return np.asarray(value).view(_Value)


class _Pointer:
    def __init__(self, storage, offset=0):
        self.storage, self.offset = storage, offset

    def __add__(self, offset):
        return _Pointer(self.storage, self.offset + offset)


class _Language:
    int32, int64 = np.int32, np.int64
    constexpr = object

    def __init__(self) -> None:
        self.row = 0

    def program_id(self, axis):
        del axis
        return _value(self.row)

    @staticmethod
    def arange(start, end):
        return _value(np.arange(start, end, dtype=np.int32))

    @staticmethod
    def load(pointer, mask=True, other=0):
        offsets, mask = np.broadcast_arrays(pointer.offset, mask)
        result = np.full(offsets.shape, other, dtype=pointer.storage.dtype)
        result[mask] = pointer.storage[offsets[mask]]
        return _value(result)

    @staticmethod
    def store(pointer, value, mask=True):
        offsets, values, mask = np.broadcast_arrays(pointer.offset, value, mask)
        pointer.storage[offsets[mask]] = values[mask]

    @staticmethod
    def minimum(a, b):
        return _value(np.minimum(a, b))

    @staticmethod
    def maximum(a, b):
        return _value(np.maximum(a, b))


class _CpuKernel:
    def __init__(self, function, language):
        self.function, self.language = function, language

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs.pop("num_warps", None)
            pointers = []
            for argument in args:
                if isinstance(argument, torch.Tensor):
                    storage = argument.as_strided(
                        (argument.untyped_storage().nbytes() // argument.element_size(),),
                        (1,),
                        storage_offset=0,
                    ).numpy()
                    argument = _Pointer(storage, argument.storage_offset())
                pointers.append(argument)
            for row in range(grid[0]):
                self.language.row = row
                self.function(*pointers, **kwargs)

        return launch


def _load_cpu_kernel() -> _CpuKernel:
    source = (
        Path(__file__).resolve().parents[5]
        / "vllm_ascend/ops/triton/qwen4_exp/prepare_qsa_rope_cache.py"
    )
    module = ast.parse(source.read_text(encoding="utf-8"))
    kernel_node = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_prepare_qsa_rope_cache_kernel"
    )
    kernel_node.decorator_list = []
    language = _Language()
    namespace = {"tl": language}
    tree = ast.fix_missing_locations(ast.Module(body=[kernel_node], type_ignores=[]))
    exec(compile(tree, str(source), "exec"), namespace)
    return _CpuKernel(namespace["_prepare_qsa_rope_cache_kernel"], language)


def test_kernel_one_dimensional_positions_clamp_and_write_split_outputs() -> None:
    kernel = _load_cpu_kernel()
    cache = torch.arange(5 * 6, dtype=torch.float32).reshape(5, 6)
    positions = torch.tensor([-2, 0, 3, 99], dtype=torch.int64)
    output = torch.zeros((4, 6), dtype=torch.float32)
    cos_output = torch.zeros((4, 3), dtype=torch.float32)
    sin_output = torch.zeros((4, 3), dtype=torch.float32)

    kernel[(4,)](
        positions,
        cache,
        output,
        cos_output,
        sin_output,
        0,
        positions.stride(0),
        cache.stride(0),
        cache.shape[0],
        positions.numel(),
        HALF_WIDTH=3,
        HAS_MROPE=False,
        WRITE_SPLIT_OUTPUT=True,
        BLOCK=4,
        num_warps=1,
    )

    expected = cache[positions.clamp(0, cache.shape[0] - 1)]
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(cos_output, expected[:, :3])
    torch.testing.assert_close(sin_output, expected[:, 3:])


def test_kernel_mrope_positions_honor_token_and_axis_strides() -> None:
    kernel = _load_cpu_kernel()
    cache = torch.arange(7 * 8, dtype=torch.float32).reshape(7, 8)
    backing = torch.tensor(
        [[-1, 99, 2, 99, 8, 99], [0, 99, 3, 99, 6, 99], [4, 99, -5, 99, 1, 99]],
        dtype=torch.int32,
    )
    positions = backing[:, ::2]
    output = torch.zeros((3, 3, 8), dtype=torch.float32)

    kernel[(9,)](
        positions,
        cache,
        output,
        output,
        output,
        positions.stride(0),
        positions.stride(1),
        cache.stride(0),
        cache.shape[0],
        positions.shape[1],
        HALF_WIDTH=4,
        HAS_MROPE=True,
        WRITE_SPLIT_OUTPUT=False,
        BLOCK=4,
        num_warps=1,
    )

    expected = cache[positions.clamp(0, cache.shape[0] - 1)]
    torch.testing.assert_close(output, expected)
