# SPDX-License-Identifier: Apache-2.0
"""CPU execution of the MoE expert mask kernel body; NPU compilation is tested separately."""

import ast
from pathlib import Path

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp import moe_expert_mask as expert_mask


class _Pointer:
    def __init__(self, tensor, offset=0):
        self.tensor = tensor
        self.offset = offset

    def __add__(self, offset):
        return _Pointer(self.tensor, self.offset + offset)


class _Language:
    constexpr = object
    program = 0

    def program_id(self, axis):
        assert axis == 0
        return torch.tensor(self.program, dtype=torch.int32)

    @staticmethod
    def arange(start, end):
        return torch.arange(start, end, dtype=torch.int32)

    @staticmethod
    def load(pointer, mask=True, other=0):
        index = torch.as_tensor(pointer.offset)
        active = torch.as_tensor(mask, dtype=torch.bool)
        index, active = torch.broadcast_tensors(index, active)
        values = pointer.tensor[torch.where(active, index, 0)]
        return torch.where(active, values, torch.full_like(values, other))

    @staticmethod
    def store(pointer, values, mask=True):
        index = torch.as_tensor(pointer.offset)
        active = torch.as_tensor(mask, dtype=torch.bool)
        index, values, active = torch.broadcast_tensors(index, values, active)
        pointer.tensor[index[active]] = values[active]

    @staticmethod
    def where(condition, a, b):
        return torch.where(condition, a, b)


class _Kernel:
    arg_names = (
        "weights_ptr",
        "ids_ptr",
        "map_ptr",
        "out_ptr",
        "n_elements",
        "num_experts",
        "BLOCK_SIZE",
    )

    def __init__(self, function, language):
        self.function = function
        self.language = language
        self.programs = 0

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.programs += grid[0]
            args = [
                kwargs[name]
                for name in (
                    "weights_ptr",
                    "ids_ptr",
                    "map_ptr",
                    "out_ptr",
                    "n_elements",
                    "num_experts",
                    "BLOCK_SIZE",
                )
            ]
            pointers = [_Pointer(arg.reshape(-1)) if isinstance(arg, torch.Tensor) else arg for arg in args]
            for program in range(grid[0]):
                self.language.program = program
                self.function(*pointers)

        return launch


def _load_cpu_kernel():
    path = Path(__file__).resolve().parents[5] / "vllm_ascend/ops/triton/qwen4_exp/moe_expert_mask.py"
    node = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "_moe_expert_mask_weights_kernel"
    )
    node.decorator_list.clear()
    language = _Language()
    scope = {"tl": language}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return _Kernel(scope[node.name], language)


@pytest.mark.parametrize("shape", [(2, 3), (300, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_moe_expert_mask_weights_matches_reference(monkeypatch, shape, dtype):
    kernel = _load_cpu_kernel()
    monkeypatch.setattr(expert_mask._MOE_EXPERT_MASK_WEIGHTS_KERNEL, "kernel", kernel)

    generator = torch.Generator().manual_seed(20261231)
    expert_map = torch.tensor([0, -1, 2, 3, -1, 5], dtype=torch.int32)
    topk_ids = torch.randint(0, expert_map.numel(), shape, dtype=torch.int32, generator=generator)
    topk_weights = torch.randn(shape, generator=generator).to(dtype)

    flat_weights = topk_weights.reshape(-1)
    flat_ids = topk_ids.reshape(-1)
    flat_ids[:5] = torch.tensor([0, 1, 2, 1, 3], dtype=torch.int32)
    flat_weights[:5] = torch.tensor([float("nan"), float("inf"), float("-inf"), 0.0, -0.0])

    actual = expert_mask.moe_expert_mask_weights(topk_weights, topk_ids, expert_map)
    expected = topk_weights * (expert_map[topk_ids] != -1)

    assert kernel.programs == (topk_weights.numel() + 1023) // 1024
    assert actual.dtype == topk_weights.dtype
    assert actual.shape == topk_weights.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_moe_expert_mask_weights_accepts_noncontiguous_inputs(monkeypatch):
    kernel = _load_cpu_kernel()
    monkeypatch.setattr(expert_mask._MOE_EXPERT_MASK_WEIGHTS_KERNEL, "kernel", kernel)

    generator = torch.Generator().manual_seed(7)
    expert_map = torch.tensor([0, -1, 2, 3], dtype=torch.int32)
    topk_weights = torch.randn(3, 8, generator=generator)[:, ::2]
    topk_ids = torch.randint(0, expert_map.numel(), (3, 8), dtype=torch.int32, generator=generator)[:, ::2]
    assert not topk_weights.is_contiguous()
    assert not topk_ids.is_contiguous()

    actual = expert_mask.moe_expert_mask_weights(topk_weights, topk_ids, expert_map)
    expected = topk_weights * (expert_map[topk_ids] != -1)

    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_moe_expert_mask_weights_masks_out_of_range_ids(monkeypatch):
    kernel = _load_cpu_kernel()
    monkeypatch.setattr(expert_mask._MOE_EXPERT_MASK_WEIGHTS_KERNEL, "kernel", kernel)

    topk_weights = torch.ones(2, 4)
    topk_ids = torch.tensor([[-1, 0, 4, 5], [0, -2, 3, 100]], dtype=torch.int32)
    expert_map = torch.tensor([0, 1, -1, 3], dtype=torch.int32)

    actual = expert_mask.moe_expert_mask_weights(topk_weights, topk_ids, expert_map)
    expected = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_moe_expert_mask_weights_empty_skips_kernel(monkeypatch):
    kernel = _load_cpu_kernel()
    monkeypatch.setattr(expert_mask._MOE_EXPERT_MASK_WEIGHTS_KERNEL, "kernel", kernel)

    actual = expert_mask.moe_expert_mask_weights(
        torch.empty(0, 2),
        torch.empty(0, 2, dtype=torch.int32),
        torch.arange(4, dtype=torch.int32),
    )

    assert actual.shape == (0, 2)
    assert kernel.programs == 0


@pytest.mark.parametrize(
    ("weights_shape", "ids_shape", "map_shape"),
    [
        ((2, 3), (2, 4), (4,)),
        ((2, 3, 1), (2, 3, 1), (4,)),
        ((2, 3), (2, 3), (4, 1)),
    ],
)
def test_moe_expert_mask_weights_rejects_invalid_shapes(weights_shape, ids_shape, map_shape):
    with pytest.raises(ValueError):
        expert_mask.moe_expert_mask_weights(
            torch.empty(weights_shape),
            torch.empty(ids_shape, dtype=torch.int32),
            torch.empty(map_shape, dtype=torch.int32),
        )
