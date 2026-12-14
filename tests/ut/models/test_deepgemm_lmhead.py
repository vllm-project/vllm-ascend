# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import deepgemm_lmhead


@pytest.mark.parametrize(
    ("backend", "available_op", "expected"),
    [
        ("auto", True, False),
        ("deep_gemm", False, False),
        ("deep_gemm", True, True),
    ],
)
def test_configure_deepgemm_lmhead(monkeypatch, backend, available_op, expected):
    load = Mock(return_value=Mock(), side_effect=None if available_op else ImportError)
    monkeypatch.setattr(deepgemm_lmhead, "_load_bf16_gemm_nt", load)
    head = SimpleNamespace()
    config = SimpleNamespace(kernel_config=SimpleNamespace(linear_backend=backend))

    deepgemm_lmhead.configure_deepgemm_lmhead(head, config)

    assert getattr(head, "projection_hook", None) is (deepgemm_lmhead.try_project if expected else None)
    if backend == "deep_gemm":
        load.assert_called_once_with()
    else:
        load.assert_not_called()


@pytest.mark.parametrize("has_bf16_kernel", [True, False])
def test_lmhead_loads_optional_external_bf16_kernel(monkeypatch, has_bf16_kernel):
    module = ModuleType("deep_gemm")
    kernel = Mock() if has_bf16_kernel else None
    if has_bf16_kernel:
        monkeypatch.setattr(module, "bf16_gemm_nt", kernel, raising=False)
    monkeypatch.setitem(sys.modules, "deep_gemm", module)
    deepgemm_lmhead._load_bf16_gemm_nt.cache_clear()
    try:
        assert deepgemm_lmhead._load_bf16_gemm_nt() is kernel
    finally:
        deepgemm_lmhead._load_bf16_gemm_nt.cache_clear()


@pytest.mark.parametrize("tp_size", [1, 4])
@pytest.mark.parametrize(
    ("rows", "head_dtype", "input_dtype", "weight_dtype", "weight_shape", "expected"),
    [
        (192, None, torch.bfloat16, torch.bfloat16, (129280, 5120), True),
        (256, torch.bfloat16, torch.bfloat16, torch.bfloat16, (129280, 5120), True),
        (48, None, torch.bfloat16, torch.bfloat16, (129280, 5120), True),
        (64, None, torch.bfloat16, torch.bfloat16, (129280, 5120), True),
        (128, None, torch.bfloat16, torch.bfloat16, (129280, 5120), True),
        (192, torch.float32, torch.bfloat16, torch.bfloat16, (129280, 5120), False),
        (192, None, torch.float16, torch.bfloat16, (129280, 5120), False),
        (192, None, torch.bfloat16, torch.float16, (129280, 5120), False),
        (192, None, torch.bfloat16, torch.bfloat16, (128256, 4096), True),
    ],
)
def test_deepgemm_lmhead_projection(
    monkeypatch, rows, head_dtype, input_dtype, weight_dtype, weight_shape, expected, tp_size
):
    hidden = torch.empty((rows, weight_shape[1]), device="meta", dtype=input_dtype)
    head = SimpleNamespace(weight=torch.empty(weight_shape, device="meta", dtype=weight_dtype), tp_size=tp_size)
    get_format = Mock(return_value=2)
    monkeypatch.setattr(deepgemm_lmhead.torch_npu, "get_npu_format", get_format, raising=False)
    native = Mock()
    monkeypatch.setattr(deepgemm_lmhead, "local_vocab_bf16", native)

    result = deepgemm_lmhead.try_project(head, hidden, head_dtype)

    if expected and tp_size == 1:
        assert result is native.return_value
        get_format.assert_called_once_with(head.weight)
        native.assert_called_once_with(hidden, head.weight)
    else:
        assert result is None
        get_format.assert_not_called()
        native.assert_not_called()


@pytest.mark.parametrize(
    ("npu_format", "strides", "expected"), [(29, (5120, 1), False), (2, (10240, 2), False), (2, (1, 129280), True)]
)
def test_deepgemm_lmhead_weight_layout(monkeypatch, npu_format, strides, expected):
    hidden = torch.empty((64, 5120), device="meta", dtype=torch.bfloat16)
    weight = torch.empty_strided((129280, 5120), strides, device="meta", dtype=torch.bfloat16)
    head = SimpleNamespace(weight=weight, tp_size=1)
    monkeypatch.setattr(deepgemm_lmhead.torch_npu, "get_npu_format", Mock(return_value=npu_format), raising=False)
    cast = Mock()
    monkeypatch.setattr(deepgemm_lmhead.torch_npu, "npu_format_cast", cast, raising=False)
    native = Mock()
    monkeypatch.setattr(deepgemm_lmhead, "local_vocab_bf16", native)

    result = deepgemm_lmhead.try_project(head, hidden, None)

    assert head.weight is weight
    assert head.weight.stride() == strides
    cast.assert_not_called()
    if expected:
        assert result is native.return_value
        native.assert_called_once_with(hidden, weight)
    else:
        assert result is None
        native.assert_not_called()
