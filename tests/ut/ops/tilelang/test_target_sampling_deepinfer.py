# SPDX-License-Identifier: Apache-2.0

import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch


@pytest.fixture
def target_sampling(monkeypatch):
    """Import real host code with compiler decorators disabled for CPU tests.

    StridedTensor records the actual PrimFunc annotations. These tests check
    the tensor ABI contract, not TileLang compilation or NPU execution.
    """
    language = MagicMock()
    language.macro = lambda function: function
    language.prim_func = lambda function: function
    language.dynamic = lambda name: name
    language.ceildiv = lambda value, divisor: (value + divisor - 1) // divisor
    language.StridedTensor = lambda shape, strides, dtype: SimpleNamespace(shape=shape, strides=strides, dtype=dtype)
    language.float = "float32"
    compiler = ModuleType("tilelang")
    compiler.__path__ = []
    compiler.jit = lambda **kwargs: lambda function: function
    compiler.PassConfigKey = SimpleNamespace(TIR_DISABLE_VECTORIZE="vectorize", TL_DISABLE_DATA_RACE_CHECK="race")
    compiler.next_power_of_2 = lambda value: 1 << (value - 1).bit_length()
    ascend = ModuleType("tilelang.ascend")
    ascend.__path__ = []
    ascend.language = language
    compiler.ascend = ascend
    kernels = SimpleNamespace(get_num_vec_cores=lambda: 8, get_max_ub_per_vector_core=lambda **kwargs: 1 << 20)
    for name, module in (
        ("tilelang", compiler),
        ("tilelang.ascend", ascend),
        ("tilelang.ascend.language", language),
        ("tile_kernels", kernels),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    native = ModuleType("vllm_ascend.worker.v2.sample.apply_top_k_top_p")
    native.apply_top_k_top_p = apply_top_k_top_p_pytorch
    monkeypatch.setitem(sys.modules, native.__name__, native)
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/worker/v2/sample/target_sampling_deepinfer.py"
    spec = importlib.util.spec_from_file_location("_target_sampling_deepinfer_unit", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("enabled", list(itertools.product((False, True), repeat=4)))
def test_optional_kernel_inputs_match_buffer_annotations(target_sampling, enabled):
    has_temperature, has_top_p, has_top_k, has_mapping = enabled
    logits = torch.empty(3, 1024, dtype=torch.bfloat16)
    output = torch.empty(3, 1024)
    parameter_rows = 5 if has_mapping else 3
    optional = (
        torch.ones(parameter_rows) if has_temperature else None,
        torch.ones(parameter_rows) if has_top_p else None,
        torch.full((parameter_rows,), 1024, dtype=torch.int64) if has_top_k else None,
        torch.tensor([4, 1, 4], dtype=torch.int32) if has_mapping else None,
    )
    arguments = target_sampling._target_sampling_kernel_inputs(logits, *optional[:3], output, optional[3])
    prim_func = target_sampling.fused_target_logits_tl(
        1024,
        logits_dtype="bfloat16",
        has_temperature=has_temperature,
        has_top_p=has_top_p,
        has_top_k=has_top_k,
        has_row_to_request=has_mapping,
        top_k_dtype="int64" if has_top_k else "int32",
        mapping_dtype="int32" if has_mapping else "int64",
    )
    assert arguments[0] is logits
    assert arguments[4] is output
    for original, present, position, name, dtype in zip(
        optional,
        enabled,
        (1, 2, 3, 5),
        ("temperatures", "top_p", "top_k", "row_to_request"),
        (torch.float32, torch.float32, torch.int32, torch.int64),
    ):
        value = arguments[position]
        assert isinstance(value, torch.Tensor)
        assert value.device == logits.device
        if present:
            assert value is original
        else:
            assert value.shape == prim_func.__annotations__[name].shape == (1,)
            assert prim_func.__annotations__[name].strides == (1,)
            assert value.dtype == dtype
            assert prim_func.__annotations__[name].dtype == str(dtype).removeprefix("torch.")


def test_placeholder_buffers_are_reused_without_allocation(target_sampling, monkeypatch):
    logits = torch.empty(3, 1024)
    output = torch.empty_like(logits)
    first = target_sampling._target_sampling_kernel_inputs(logits, None, None, None, output, None)
    monkeypatch.setattr(target_sampling.torch, "empty", MagicMock(side_effect=AssertionError("Unexpected allocation")))
    second = target_sampling._target_sampling_kernel_inputs(logits, None, None, None, output, None)
    assert all(first[position] is second[position] for position in (1, 2, 3, 5))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mapping_dtype", [None, torch.int32, torch.int64])
@pytest.mark.parametrize(
    ("probabilities", "top_p", "expected_kept"),
    [([0.5, 0.3, 0.2], 0.6, [True, False, False]), ([0.4, 0.3, 0.3], 1.0, [True, True, True])],
)
def test_native_top_k_preserves_ordering_and_ties(
    target_sampling, dtype, mapping_dtype, probabilities, top_p, expected_kept
):
    logits = torch.tensor([probabilities], dtype=torch.float32).log().to(dtype)
    original = logits.clone()
    mapping = torch.tensor([2], dtype=mapping_dtype) if mapping_dtype is not None else None
    parameter_rows = 3 if mapping is not None else 1
    temperature = torch.ones(parameter_rows)
    top_p = torch.full((parameter_rows,), top_p)
    top_k = torch.full((parameter_rows,), 2, dtype=torch.int64)
    output = target_sampling._native_target_logits(logits, temperature, top_p, top_k, mapping)
    assert output.dtype == torch.float32
    assert torch.equal(torch.isfinite(output), torch.tensor([expected_kept]))
    assert torch.equal(logits, original)


def test_native_fallback_scales_temperature_and_preserves_input(target_sampling):
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]], dtype=torch.bfloat16)
    original = logits.clone()
    output = target_sampling._native_target_logits(
        logits,
        torch.tensor([0.0, 0.5]),
        None,
        torch.tensor([-1, 3]),
        torch.tensor([1, 0]),
    )
    torch.testing.assert_close(output, logits.float() / torch.tensor([[0.5], [1.0]]))
    assert torch.equal(logits, original)
