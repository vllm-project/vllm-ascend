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

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.lora import lora_ops


def _patch_c_ascend(**ops):
    fake = SimpleNamespace(**ops)
    return patch.object(torch.ops, "_C_ascend", fake, create=True)


def test_bgmv_shrink_forwards_scale_in_kernel_order() -> None:
    shrink = Mock(return_value="shrink")
    inputs = torch.ones(2, 4)
    weights = torch.ones(3, 8, 4)
    output = torch.zeros(2, 8)
    indices = torch.tensor([0, -1])
    with _patch_c_ascend(bgmv_shrink=shrink):
        assert lora_ops.bgmv_shrink(inputs, weights, output, indices, scaling=0.5) == "shrink"
    shrink.assert_called_once_with(inputs, weights, indices, output, 0.5)


def test_bgmv_expand_uses_full_output_width_and_drops_add_inputs() -> None:
    expand = Mock(return_value=None)
    inputs = torch.ones(2, 8)
    weights = torch.ones(3, 16, 8)
    output = torch.zeros(2, 16)
    indices = torch.tensor([1, 0])
    with _patch_c_ascend(bgmv_expand=expand):
        assert lora_ops.bgmv_expand(inputs, weights, output, indices, add_inputs=False) is output
    expand.assert_called_once_with(inputs, weights, indices, output, 0, 16)


def test_bgmv_expand_slice_forwards_offset_and_size() -> None:
    expand = Mock(return_value=None)
    inputs = torch.ones(2, 4)
    weights = torch.ones(3, 4, 4)
    output = torch.zeros(2, 12)
    indices = torch.tensor([0, 1])
    with _patch_c_ascend(bgmv_expand=expand):
        assert (
            lora_ops.bgmv_expand_slice(inputs, weights, output, indices, slice_offset=4, slice_size=4, add_inputs=False)
            is output
        )
    expand.assert_called_once_with(inputs, weights, indices, output, 4, 4)


@pytest.mark.parametrize("use_sgmv", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("add_inputs", [True, False])
def test_expand_falls_back_to_torch_ops_when_slice_smaller_than_rank(
    use_sgmv: bool, dtype: torch.dtype, add_inputs: bool
) -> None:
    kernel_mock = Mock(side_effect=AssertionError("custom kernel must not be called when rank > slice_size"))
    sgmv_py_mock = Mock(side_effect=AssertionError("unsized torch_ops.sgmv_expand_slice must not be called"))
    rank, slice_offset, slice_size = 16, 8, 4
    # Non-uniform seq_len [2, 1] -> 3 tokens (2 on adapter 0, 1 on inactive -1)
    inputs = torch.arange(3 * rank, dtype=torch.float32).reshape(3, rank) * 0.01
    weights = torch.ones(2, 1, slice_size, rank, dtype=dtype)
    weights[1].fill_(2.0)
    output = torch.full((3, slice_offset + slice_size), 1.0, dtype=dtype)
    seq_indices = torch.tensor([0, -1], dtype=torch.int64)
    tok_indices = torch.tensor([0, 0, -1], dtype=torch.int64)
    seq_start = torch.tensor([0, 2], dtype=torch.int64)
    seq_len = torch.tensor([2, 1], dtype=torch.int64)

    with (
        _patch_c_ascend(bgmv_expand=kernel_mock, sgmv_expand=kernel_mock),
        patch.object(lora_ops.torch_ops, "sgmv_expand_slice", sgmv_py_mock),
    ):
        if use_sgmv:
            res = lora_ops.sgmv_expand_slice(
                inputs,
                weights,
                output,
                seq_start,
                seq_len,
                seq_indices,
                2,
                2,
                3,
                slice_offset,
                slice_size,
                add_inputs=add_inputs,
            )
        else:
            res = lora_ops.bgmv_expand_slice(
                inputs, weights, output, tok_indices, slice_offset, slice_size, add_inputs=add_inputs
            )
    assert res is output
    kernel_mock.assert_not_called()
    sgmv_py_mock.assert_not_called()
    torch.testing.assert_close(output[:, :slice_offset], torch.ones(3, slice_offset, dtype=dtype))
    base = 1.0 if add_inputs else 0.0
    for row in (0, 1):
        expected = base + inputs[row].to(dtype) @ weights[0, 0].t()
        torch.testing.assert_close(output[row, slice_offset:], expected, atol=2e-2, rtol=2e-2)
    # Inactive (-1) row remains unchanged for both add_inputs=True and add_inputs=False
    torch.testing.assert_close(output[2, slice_offset:], torch.ones(slice_size, dtype=dtype), atol=0, rtol=0)


@pytest.mark.parametrize("use_sgmv", [False, True])
@pytest.mark.parametrize("add_inputs", [True, False])
def test_expand_full_falls_back_to_torch_ops_when_output_smaller_than_rank(use_sgmv: bool, add_inputs: bool) -> None:
    kernel_mock = Mock(side_effect=AssertionError("custom kernel must not be called when rank > output_size"))
    sgmv_py_mock = Mock(side_effect=AssertionError("unsized torch_ops.sgmv_expand must not be called"))
    rank, out_dim = 16, 4
    inputs = torch.ones(3, rank, dtype=torch.float32) * 0.1
    weights = torch.ones(2, 1, out_dim, rank, dtype=torch.bfloat16)
    output = torch.full((3, out_dim), 3.0, dtype=torch.bfloat16)
    seq_indices = torch.tensor([0, -1], dtype=torch.int64)
    tok_indices = torch.tensor([0, 0, -1], dtype=torch.int64)
    seq_start = torch.tensor([0, 2], dtype=torch.int64)
    seq_len = torch.tensor([2, 1], dtype=torch.int64)

    with (
        _patch_c_ascend(bgmv_expand=kernel_mock, sgmv_expand=kernel_mock),
        patch.object(lora_ops.torch_ops, "sgmv_expand", sgmv_py_mock),
    ):
        if use_sgmv:
            res = lora_ops.sgmv_expand(
                inputs, weights, output, seq_start, seq_len, seq_indices, 2, 2, 3, add_inputs=add_inputs
            )
        else:
            res = lora_ops.bgmv_expand(inputs, weights, output, tok_indices, add_inputs=add_inputs)
    assert res is output
    kernel_mock.assert_not_called()
    sgmv_py_mock.assert_not_called()
    exp_val = 4.6 if add_inputs else 1.6
    torch.testing.assert_close(
        output[:2],
        torch.full((2, out_dim), exp_val, dtype=torch.bfloat16),
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(output[2], torch.full((out_dim,), 3.0, dtype=torch.bfloat16), atol=0, rtol=0)


def test_sgmv_wrappers_drop_unused_batch_metadata() -> None:
    shrink = Mock(return_value="sgmv_shrink")
    expand = Mock(return_value=None)
    inputs = torch.ones(4, 8)
    a_weights = torch.ones(2, 16, 8)
    b_weights = torch.ones(2, 32, 16)
    output = torch.zeros(4, 16)
    expand_out = torch.zeros(4, 32)
    seq_len = torch.tensor([2, 2])
    indices = torch.tensor([0, 1])
    unused = torch.tensor([0, 2])
    with _patch_c_ascend(sgmv_shrink=shrink, sgmv_expand=expand):
        assert lora_ops.sgmv_shrink(inputs, a_weights, output, unused, seq_len, indices, 2, 2, 4, 0.25) == "sgmv_shrink"
        assert (
            lora_ops.sgmv_expand(
                inputs,
                b_weights,
                expand_out,
                unused,
                seq_len,
                indices,
                2,
                2,
                4,
                add_inputs=True,
            )
            is expand_out
        )
        assert (
            lora_ops.sgmv_expand_slice(
                inputs,
                b_weights,
                expand_out,
                unused,
                seq_len,
                indices,
                2,
                2,
                4,
                slice_offset=8,
                slice_size=16,
                add_inputs=True,
            )
            is expand_out
        )
    shrink.assert_called_once_with(inputs, a_weights, indices, seq_len, output, 0.25)
    assert expand.call_args_list[0].args == (inputs, b_weights, indices, seq_len, expand_out, 0, 32)
    assert expand.call_args_list[1].args == (inputs, b_weights, indices, seq_len, expand_out, 8, 16)


def test_lora_is_capturing_v1_forward_context() -> None:
    fake_npu = SimpleNamespace(is_current_stream_capturing=lambda: False)
    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=SimpleNamespace(capturing=True)),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=None)),
        patch.object(torch, "npu", fake_npu, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=SimpleNamespace(capturing=False)),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=False)),
        patch.object(torch, "npu", fake_npu, create=True),
    ):
        assert lora_ops._lora_is_capturing() is False


def test_lora_is_capturing_v2_forward_context_without_capturing_attr() -> None:
    # V2 ForwardContext does not define a `.capturing` attribute; `_lora_is_capturing()`
    # must not short-circuit on AttributeError before checking `_EXTRA_CTX` or stream capture.
    v2_fc = SimpleNamespace(additional_kwargs={})
    fake_npu_idle = SimpleNamespace(is_current_stream_capturing=lambda: False)
    fake_npu_capturing = SimpleNamespace(is_current_stream_capturing=lambda: True)

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=True)),
        patch.object(torch, "npu", fake_npu_idle, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=False)),
        patch.object(torch, "npu", fake_npu_capturing, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=None)),
        patch.object(torch, "npu", fake_npu_idle, create=True),
    ):
        assert lora_ops._lora_is_capturing() is False


@pytest.mark.parametrize("single_lora_slot", [True, False])
def test_lora_linear_skips_when_wrapper_no_lora(single_lora_slot: bool) -> None:
    class _DummyWrapper:
        def __init__(self) -> None:
            self.no_lora = True
            self._single_lora_slot = single_lora_slot
            self._lora_linear_kernel = Mock()
            self._lora_linear_matmul = Mock()

    wrapper = _DummyWrapper()
    wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wrapper_id] = wrapper
    y = torch.full((4, 8), 3.0, dtype=torch.bfloat16)
    expected = y.clone()
    x = torch.ones((4, 8), dtype=torch.bfloat16)
    a = [torch.ones((1, 1, 2, 8), dtype=torch.bfloat16)]
    b = [torch.ones((1, 1, 8, 2), dtype=torch.bfloat16)]

    try:
        with patch.object(lora_ops, "_try_lora_linear_triton", return_value=True) as mock_triton:
            lora_ops.lora_linear(wrapper_id, y, x, a, b, 1.0, [8], None, None, True)
        mock_triton.assert_not_called()
        wrapper._lora_linear_matmul.assert_not_called()
        wrapper._lora_linear_kernel.assert_not_called()
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    finally:
        lora_ops._LORA_WRAPPERS.pop(wrapper_id, None)


def test_sgmv_expand_narrow_output_slices_padded_batch() -> None:
    inputs = torch.ones((6, 8), dtype=torch.float32)
    lora_b = torch.ones((1, 4, 8), dtype=torch.float32)
    seq_lens = torch.tensor([1, 3], dtype=torch.long)
    lora_indices = torch.tensor([0, -1], dtype=torch.long)
    seq_starts = torch.tensor([0, 1], dtype=torch.long)

    out_full = torch.zeros((6, 4), dtype=torch.float32)
    out_slice = torch.zeros((6, 8), dtype=torch.float32)
    seen: list[tuple[int, int, list[int]]] = []

    def _fake_bgmv_expand(inp, _w, out, idx, add_inputs=False):
        seen.append((inp.size(0), out.size(0), idx.tolist()))
        out.fill_(1.0)

    def _fake_bgmv_expand_slice(inp, _w, out, idx, slice_offset, slice_size, add_inputs=False):
        seen.append((inp.size(0), out.size(0), idx.tolist()))
        out[:, slice_offset : slice_offset + slice_size].fill_(2.0)

    with (
        patch.object(lora_ops.torch_ops, "bgmv_expand", side_effect=_fake_bgmv_expand),
        patch.object(lora_ops.torch_ops, "bgmv_expand_slice", side_effect=_fake_bgmv_expand_slice),
    ):
        lora_ops.sgmv_expand(inputs, lora_b, out_full, seq_starts, seq_lens, lora_indices, 2, 3, 4)
        lora_ops.sgmv_expand_slice(inputs, lora_b, out_slice, seq_starts, seq_lens, lora_indices, 2, 3, 4, 2, 4)
        lora_ops.sgmv_expand(inputs, lora_b, out_full, seq_starts, seq_lens, lora_indices, 0, 0, 0)

    assert seen == [(4, 4, [0, -1, -1, -1]), (4, 4, [0, -1, -1, -1])]
    assert torch.all(out_full[:4] == 1.0) and torch.all(out_full[4:] == 0.0)
    assert torch.all(out_slice[:4, 2:6] == 2.0) and torch.all(out_slice[4:] == 0.0)
