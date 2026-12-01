#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

import vllm_ascend.ops.register_custom_ops  # noqa: F401
from vllm_ascend.ops.triton.static_quantize import _static_quantize_kernel, quantize, register_static_quantize_warmup
from vllm_ascend.ops.triton.static_quantize_tiling import _quantize_tiling
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, get_vectorcore_num, init_device_properties_triton

DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def _clear_kernel_cache(kernel) -> None:
    device = torch.npu.current_device()
    if hasattr(kernel, "device_caches"):
        kernel.device_caches[device][0].clear()
    elif hasattr(kernel, "cache") and device in kernel.cache:
        kernel.cache[device].clear()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "rows,width",
    [(0, 17), (1, 2048), (6, 8192), (9, 257), (129, 8192), (257, 1536), (257, 2048)],
)
@pytest.mark.parametrize("scalar_param", [False, True])
def test_projection_quantize_matches_cann(dtype: torch.dtype, rows: int, width: int, scalar_param: bool) -> None:
    # Cover exact RNE ties, fractional scaling, saturation, and non-finite inputs
    # across decode (BLOCK_ROWS=1) and multi-row prefill (BLOCK_ROWS>1) shapes.
    values = torch.tensor(
        [-float("inf"), -128.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 127.5, float("inf"), float("nan")],
        device="npu",
        dtype=dtype,
    )
    index = torch.arange(rows * width, device="npu") % len(values)
    x = values[index].reshape(rows, width).contiguous()
    param_shape = (1,) if scalar_param else (width,)
    for reciprocal_val, offset_val in ((1.0, 0.0), (0.375, -0.25)):
        reciprocal = torch.full(param_shape, reciprocal_val, device="npu", dtype=dtype)
        offset = torch.full(param_shape, offset_val, device="npu", dtype=dtype)
        expected = torch_npu.npu_quantize(x, reciprocal, offset, torch.qint8, -1, False)
        with patch.object(torch_npu, "npu_quantize", side_effect=AssertionError("unexpected native fallback")):
            actual = quantize(x, reciprocal, offset)
        assert actual.dtype == torch.int8 and actual.is_contiguous()
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", DTYPES)
def test_projection_quantize_column_split_and_multi_column_loop(dtype: torch.dtype) -> None:
    init_device_properties_triton()
    cores = get_vectorcore_num()
    ub_bytes = get_ub_size_bytes()
    # Pick a width exceeding one UB row tile to exercise both column_cores > 1
    # (small M) and single-core multi-column looping (M > vector_cores).
    width = 1
    while _quantize_tiling(2, width, dtype.itemsize, dtype.itemsize, cores, ub_bytes).column_cores == 1:
        width *= 2
    width += 1
    small_plan = _quantize_tiling(2, width, dtype.itemsize, dtype.itemsize, cores, ub_bytes)
    large_plan = _quantize_tiling(cores + 5, width, dtype.itemsize, dtype.itemsize, cores, ub_bytes)
    assert small_plan.column_cores > 1
    assert large_plan.column_cores == 1 and large_plan.column_factor > large_plan.block_cols

    reciprocal = torch.full((width,), 0.375, device="npu", dtype=dtype)
    offset = torch.full((width,), -0.25, device="npu", dtype=dtype)
    for rows in (2, cores + 5):
        x = torch.randn((rows, width), device="npu", dtype=dtype)
        expected = torch_npu.npu_quantize(x, reciprocal, offset, torch.qint8, -1, False)
        with patch.object(torch_npu, "npu_quantize", side_effect=AssertionError("unexpected native fallback")):
            actual = quantize(x, reciprocal, offset)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", DTYPES)
def test_projection_quantize_fallback_matches_cann(dtype: torch.dtype) -> None:
    reciprocal = torch.full((256,), 0.375, device="npu", dtype=dtype)
    offset = torch.full((256,), -0.25, device="npu", dtype=dtype)
    strided = torch.randn((4, 512), device="npu", dtype=dtype)[:, ::2]
    rank3 = torch.randn((2, 3, 256), device="npu", dtype=dtype)
    for x in (strided, rank3):
        expected = torch_npu.npu_quantize(x, reciprocal, offset, torch.qint8, -1, False)
        actual = quantize(x, reciprocal, offset)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("width", [1536, 2048])
def test_projection_quantize_warmup_covers_dynamic_rows_and_unaligned_views(width: int) -> None:
    dtype = torch.bfloat16
    reciprocal = torch.full((width,), 0.375, device="npu", dtype=dtype)
    offset = torch.full((width,), -0.25, device="npu", dtype=dtype)

    # Clear the in-process cache and verify an unwarmed launch requires compilation.
    _clear_kernel_cache(_static_quantize_kernel)
    with (
        patch.object(_static_quantize_kernel, "compile", side_effect=AssertionError("compile attempted")),
        pytest.raises(AssertionError, match="compile attempted"),
    ):
        quantize(torch.randn((1, width), device="npu", dtype=dtype), reciprocal, offset)

    registry = JitWarmupRegistry(None)
    with registry.activate():
        register_static_quantize_warmup(dtype=dtype, width=width)
    registry.warmup()

    with patch.object(_static_quantize_kernel, "compile", side_effect=AssertionError("unexpected runtime compilation")):
        for rows in (1, 3, 6, 17, 65, 129, 257):
            x = torch.randn((rows, width), device="npu", dtype=dtype)
            expected = torch_npu.npu_quantize(x, reciprocal, offset, torch.qint8, -1, False)
            actual = quantize(x, reciprocal, offset)
            assert torch.equal(actual, expected)

        # Contiguous offset views whose base pointer is not 16-byte aligned must
        # reuse the warmed binary without triggering alignment recompilation.
        buf = torch.randn(6 * width + 1, device="npu", dtype=dtype)
        unaligned_x = buf[1:].view(6, width)
        assert unaligned_x.is_contiguous() and unaligned_x.data_ptr() % 16 != 0
        expected = torch_npu.npu_quantize(unaligned_x, reciprocal, offset, torch.qint8, -1, False)
        actual = quantize(unaligned_x, reciprocal, offset)
        assert torch.equal(actual, expected)


def test_projection_quantize_pcp_weight_switch_replay() -> None:
    dtype = torch.bfloat16
    local_width = 4096
    full_width = 8192
    _clear_kernel_cache(_static_quantize_kernel)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        register_static_quantize_warmup(dtype=dtype, width=local_width)
        register_static_quantize_warmup(dtype=dtype, width=full_width)
    registry.warmup()

    local_reciprocal = torch.full((local_width,), 0.5, device="npu", dtype=dtype)
    local_offset = torch.full((local_width,), 1.0, device="npu", dtype=dtype)
    full_reciprocal = torch.full((full_width,), 0.75, device="npu", dtype=dtype)
    full_offset = torch.full((full_width,), -1.0, device="npu", dtype=dtype)
    param_reciprocal = torch.empty(0, device="npu", dtype=dtype)
    param_offset = torch.empty(0, device="npu", dtype=dtype)
    param_reciprocal.set_(local_reciprocal)
    param_offset.set_(local_offset)

    op = torch.ops.vllm.ascend_triton_projection_quantize
    decode_x = torch.randn((6, local_width), device="npu", dtype=dtype)
    prefill_x = torch.randn((129, full_width), device="npu", dtype=dtype)

    with (
        patch.object(_static_quantize_kernel, "compile", side_effect=AssertionError("unexpected runtime compilation")),
        patch.object(torch_npu, "npu_quantize", side_effect=AssertionError("unexpected native fallback")),
    ):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            decode_out = op(decode_x, param_reciprocal, param_offset)

        param_reciprocal.set_(full_reciprocal)
        param_offset.set_(full_offset)
        prefill_out = op(prefill_x, param_reciprocal, param_offset)

        param_reciprocal.set_(local_reciprocal)
        param_offset.set_(local_offset)
        local_reciprocal.fill_(1.25)
        local_offset.fill_(-0.5)
        graph.replay()

    expected_prefill = torch_npu.npu_quantize(prefill_x, full_reciprocal, full_offset, torch.qint8, -1, False)
    expected_decode = torch_npu.npu_quantize(decode_x, local_reciprocal, local_offset, torch.qint8, -1, False)
    assert torch.equal(prefill_out, expected_prefill)
    assert torch.equal(decode_out, expected_decode)


def test_projection_quantize_replay_reads_live_parameters() -> None:
    x = torch.ones((6, 2048), dtype=torch.bfloat16, device="npu")
    reciprocal = torch.ones(2048, dtype=x.dtype, device=x.device)
    offset = torch.zeros_like(reciprocal)
    op = torch.ops.vllm.ascend_triton_projection_quantize
    op(x, reciprocal, offset)
    graph = torch.npu.NPUGraph()
    with (
        patch.object(torch_npu, "npu_quantize", side_effect=AssertionError("unexpected native fallback")),
        torch.npu.graph(graph),
    ):
        out = op(x, reciprocal, offset)
    for recip_val, offset_val in ((0.5, 1.0), (1.25, -0.5), (5.0, 1.0)):
        reciprocal.fill_(recip_val)
        offset.fill_(offset_val)
        graph.replay()
        expected = torch_npu.npu_quantize(x, reciprocal, offset, torch.qint8, -1, False)
        assert torch.equal(out, expected)
