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
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from vllm_ascend.lora import lora_ops


def _patch_c_ascend(**ops):
    fake = SimpleNamespace(**ops)
    return patch.object(torch.ops, "_C_ascend", fake, create=True)


def test_bgmv_shrink_forwards_scale_in_kernel_order() -> None:
    shrink = Mock(return_value="shrink")
    inputs = torch.ones(2, 4, dtype=torch.bfloat16)
    weights = torch.ones(3, 8, 4, dtype=torch.bfloat16)
    output = torch.zeros(2, 8)
    indices = torch.tensor([0, -1])
    with _patch_c_ascend(bgmv_shrink=shrink):
        assert lora_ops.bgmv_shrink(inputs, weights, output, indices, scaling=0.5) == "shrink"
    shrink.assert_called_once_with(inputs, weights, indices, output, 0.5)


def test_bgmv_expand_uses_full_output_width_and_drops_add_inputs() -> None:
    expand = Mock(return_value=None)
    inputs = torch.ones(2, 8)
    weights = torch.ones(3, 16, 8, dtype=torch.bfloat16)
    output = torch.zeros(2, 16, dtype=torch.bfloat16)
    indices = torch.tensor([1, 0])
    with _patch_c_ascend(bgmv_expand=expand):
        assert lora_ops.bgmv_expand(inputs, weights, output, indices, add_inputs=False) is output
    expand.assert_called_once_with(inputs, weights, indices, output, 0, 16)


def test_bgmv_expand_slice_forwards_offset_and_size() -> None:
    expand = Mock(return_value=None)
    inputs = torch.ones(2, 8)
    weights = torch.ones(3, 4, 8, dtype=torch.bfloat16)
    output = torch.zeros(2, 12, dtype=torch.bfloat16)
    indices = torch.tensor([0, 1])
    with _patch_c_ascend(bgmv_expand=expand):
        assert (
            lora_ops.bgmv_expand_slice(inputs, weights, output, indices, slice_offset=4, slice_size=4, add_inputs=False)
            is output
        )
    expand.assert_called_once_with(inputs, weights, indices, output, 4, 4)


def test_sgmv_wrappers_drop_unused_batch_metadata() -> None:
    shrink = Mock(return_value="sgmv_shrink")
    expand = Mock(return_value=None)
    inputs = torch.ones(4, 8, dtype=torch.bfloat16)
    a_weights = torch.ones(2, 16, 8, dtype=torch.bfloat16)
    b_weights = torch.ones(2, 32, 16, dtype=torch.bfloat16)
    output = torch.zeros(4, 16)
    expand_out = torch.zeros(4, 32, dtype=torch.bfloat16)
    seq_len = torch.tensor([2, 2])
    indices = torch.tensor([0, 1])
    unused = torch.tensor([0, 2])
    with _patch_c_ascend(sgmv_shrink=shrink, sgmv_expand=expand):
        assert lora_ops.sgmv_shrink(inputs, a_weights, output, unused, seq_len, indices, 2, 2, 4, 0.25) == "sgmv_shrink"
        assert (
            lora_ops.sgmv_expand(
                output,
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
                output,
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
    assert expand.call_args_list[0].args == (output, b_weights, indices, seq_len, expand_out, 0, 32)
    assert expand.call_args_list[1].args == (output, b_weights, indices, seq_len, expand_out, 8, 16)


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


@pytest.mark.parametrize(
    ("fn_name", "in_dtype", "w_dtype", "out_dtype", "extra_args", "err_match"),
    [
        ("bgmv_shrink", torch.bfloat16, torch.float16, torch.float32, (1.0,), "matching inputs and lora_a_weights"),
        ("bgmv_expand_slice", torch.float32, torch.float16, torch.bfloat16, (0, 16), "matching output_tensor"),
        ("sgmv_shrink", torch.bfloat16, torch.float16, torch.float32, (1.0,), "matching inputs and lora_a_weights"),
        ("sgmv_expand_slice", torch.float32, torch.float16, torch.bfloat16, (0, 16), "matching output_tensor"),
        ("bgmv_shrink", torch.bfloat16, torch.bfloat16, torch.float16, (1.0,), "float32 output_tensor"),
        ("bgmv_expand", torch.float16, torch.bfloat16, torch.bfloat16, (), "float32 inputs"),
        ("sgmv_shrink", torch.bfloat16, torch.bfloat16, torch.float16, (1.0,), "float32 output_tensor"),
        ("sgmv_expand", torch.float16, torch.bfloat16, torch.bfloat16, (), "float32 inputs"),
        ("bgmv_shrink", torch.float32, torch.float32, torch.float32, (1.0,), "float16 or bfloat16 inputs"),
        ("bgmv_expand", torch.float32, torch.float32, torch.float32, (), "float16 or bfloat16 output_tensor"),
    ],
)
def test_direct_bgmv_sgmv_wrappers_reject_mismatched_dtypes(
    fn_name: str,
    in_dtype: torch.dtype,
    w_dtype: torch.dtype,
    out_dtype: torch.dtype,
    extra_args: tuple,
    err_match: str,
) -> None:
    is_shrink = "shrink" in fn_name
    inputs = torch.ones((2, 16 if is_shrink else 8), dtype=in_dtype)
    weights = torch.ones((2, 8, 16) if is_shrink else (2, 16, 8), dtype=w_dtype)
    output = torch.zeros((2, 8 if is_shrink else 16), dtype=out_dtype)
    indices = torch.tensor([0, -1])
    fn = getattr(lora_ops, fn_name)
    args = (
        (inputs, weights, output, torch.tensor([0, 1]), torch.tensor([1, 1]), indices, 2, 1, 2, *extra_args)
        if fn_name.startswith("sgmv")
        else (inputs, weights, output, indices, *extra_args)
    )
    with pytest.raises(ValueError, match=err_match):
        fn(*args)


@pytest.mark.parametrize(
    ("y_cols", "b_rows", "packed_b_cols", "slices"),
    [
        (32, 16, None, [16]),
        (32, 16, 16, [16]),
        (16, 8, None, [16]),
        (1, 1, None, [1]),
        (1, 1, 1, [1]),
        (20, 16, 20, [16, 4]),
    ],
)
def test_try_lora_linear_triton_rejects_padded_and_narrow_slice_layouts(
    y_cols: int, b_rows: int, packed_b_cols: int | None, slices: list[int]
) -> None:
    wrapper = SimpleNamespace(_single_lora_mask=torch.ones((2, 1), dtype=torch.bfloat16), _lora_triton_workspaces={})
    x = torch.ones((2, 32), dtype=torch.bfloat16)
    y = torch.zeros((2, y_cols), dtype=torch.bfloat16)
    a = [torch.ones((1, 1, 16, 32), dtype=torch.bfloat16) for _ in slices]
    b = [torch.ones((1, 1, s if len(slices) > 1 else b_rows, 16), dtype=torch.bfloat16) for s in slices]
    total_rank = 16 * len(slices)
    packed_a = torch.ones((1, 1, total_rank, 32), dtype=torch.bfloat16) if len(slices) > 1 else None
    packed_b = (
        torch.ones((1, 1, total_rank, packed_b_cols), dtype=torch.bfloat16) if packed_b_cols is not None else None
    )
    with (
        patch.object(lora_ops, "_HAS_TRITON", True),
        patch.object(lora_ops, "_lora_is_capturing", return_value=True),
        patch.object(lora_ops, "_lora_shrink_splitk_kernel", MagicMock(), create=True) as shrink_k,
        patch.object(lora_ops, "_lora_expand_kernel", MagicMock(), create=True) as expand_k,
        patch.object(lora_ops, "_lora_expand_sliced_kernel", MagicMock(), create=True) as sliced_k,
    ):
        assert lora_ops._try_lora_linear_triton(wrapper, y, x, a, b, 1.0, slices, packed_a, packed_b) is False
    shrink_k.__getitem__.assert_not_called()
    expand_k.__getitem__.assert_not_called()
    sliced_k.__getitem__.assert_not_called()
