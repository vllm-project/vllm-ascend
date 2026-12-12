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

import gc
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU


def _make_wrapper(
    *,
    is_prefill=False,
    no_lora=False,
    device_type=AscendDeviceType.A2,
    capturing=False,
) -> PunicaWrapperNPU:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = no_lora
    wrapper.ascend_device_type = device_type
    wrapper._in_graph_mode = Mock(return_value=capturing)
    wrapper.bgmv_shrink = Mock()
    wrapper.bgmv_expand = Mock()
    wrapper.bgmv_expand_slice = Mock()
    wrapper.sgmv_shrink = Mock()
    wrapper.sgmv_expand = Mock()
    wrapper.sgmv_expand_slice = Mock()
    # PunicaWrapperBase exposes these as read-only properties.
    wrapper.batch_size = 1
    wrapper.max_length = 1
    wrapper.token_nums = 1
    wrapper._seq_start_locs = torch.tensor([0])
    wrapper._seq_lengths = torch.tensor([1])
    wrapper._lora_indices_per_batch = torch.tensor([0])
    wrapper._token_lora_indices = torch.tensor([0, 1, 2, 3])
    wrapper._sampler_indices = torch.tensor([1, 0, 1, 0])
    wrapper.indices_len = [2, 2, 2, 2]
    return wrapper


@pytest.mark.parametrize(
    ("device_type", "max_lora_rank", "expect_torch_ops"),
    [
        (AscendDeviceType._310P, 8, False),
        (AscendDeviceType.A5, 16, True),
        (AscendDeviceType.A2, 128, True),
        (AscendDeviceType.A2, 16, False),
    ],
)
def test_punica_init_selects_kernel_backend(device_type, max_lora_rank, expect_torch_ops) -> None:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(device_type),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=device_type,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes") as refresh,
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=max_lora_rank,
                max_loras=2,
                fully_sharded_loras=False,
            ),
        )
    refresh.assert_called_once()
    if expect_torch_ops:
        assert wrapper.bgmv_shrink is lora_ops.bgmv_shrink_torch
        assert wrapper._use_custom_lora_ops is False
    else:
        assert wrapper.bgmv_shrink is lora_ops.bgmv_shrink
        assert wrapper._use_custom_lora_ops is True


def test_punica_init_allocates_single_lora_mask_on_310p() -> None:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType._310P),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType._310P,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=32,
                max_loras=1,
                fully_sharded_loras=False,
                lora_dtype=torch.float16,
            ),
        )
    # The Triton/matmul fast path stays A2/A3-only, but the mask must exist so
    # the shape fallback works when a direct kernel rejects rank > slice size.
    assert wrapper._single_lora_slot is False
    assert wrapper._single_lora_mask is not None


def test_lora_linear_falls_back_to_matmul_when_rank_exceeds_slice() -> None:
    wrapper = _make_wrapper(device_type=AscendDeviceType._310P)
    wrapper._single_lora_slot = False
    wrapper._single_lora_mask = torch.ones(4, 1, dtype=torch.float16)
    wrapper._lora_linear_kernel = Mock()
    wrapper._lora_linear_matmul = Mock()
    wrapper._wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wrapper._wrapper_id] = wrapper

    y = torch.zeros(2, 32, dtype=torch.float16)
    x = torch.ones(2, 8, dtype=torch.float16)
    a = [torch.zeros(1, 1, 32, 8, dtype=torch.float16) for _ in range(2)]
    b = [torch.zeros(1, 1, 16, 32, dtype=torch.float16) for _ in range(2)]
    packed_a = torch.zeros(1, 1, 32, 8, dtype=torch.float16)
    packed_b = torch.zeros(1, 1, 32, 32, dtype=torch.float16)

    lora_ops.lora_linear(wrapper._wrapper_id, y, x, a, b, 1.0, [16, 16], packed_a, packed_b, True)

    wrapper._lora_linear_kernel.assert_not_called()
    wrapper._lora_linear_matmul.assert_called_once()


def test_prefill_calls_sgmv_when_lora_active() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_called_once()
    wrapper.sgmv_expand_slice.assert_called_once()


def test_prefill_shrink_and_expand_skip_when_no_lora() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=True)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()


def test_decode_always_invokes_bgmv() -> None:
    wrapper = _make_wrapper(is_prefill=False, no_lora=True)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 0.5)
    wrapper._apply_expand(y, x, weights, 2, 4, False)
    wrapper.bgmv_shrink.assert_called_once()
    wrapper.bgmv_expand_slice.assert_called_once()
    assert torch.equal(wrapper.bgmv_shrink.call_args.args[3], torch.tensor([0, 1]))


@pytest.mark.parametrize(
    ("is_prefill", "capturing", "device_type", "expected"),
    [
        (False, True, AscendDeviceType._310P, False),
        (False, False, AscendDeviceType._310P, False),
        (True, True, AscendDeviceType._310P, False),
        (True, False, AscendDeviceType._310P, True),
        (True, True, AscendDeviceType.A2, True),
        (True, False, AscendDeviceType.A2, True),
    ],
)
def test_use_sgmv_selects_kernel_by_phase_device_and_capture(is_prefill, capturing, device_type, expected) -> None:
    wrapper = _make_wrapper(is_prefill=is_prefill, device_type=device_type, capturing=capturing)
    assert wrapper._use_sgmv() is expected


def test_prefill_falls_back_to_bgmv_during_graph_capture_on_310p() -> None:
    wrapper = _make_wrapper(is_prefill=True, device_type=AscendDeviceType._310P, capturing=True)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()
    wrapper.bgmv_shrink.assert_called_once()
    wrapper.bgmv_expand_slice.assert_called_once()
    assert torch.equal(wrapper.bgmv_shrink.call_args.args[3], torch.tensor([0, 1]))


def test_prefill_keeps_sgmv_when_eager_on_310p() -> None:
    wrapper = _make_wrapper(is_prefill=True, device_type=AscendDeviceType._310P, capturing=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_called_once()
    wrapper.sgmv_expand_slice.assert_called_once()
    wrapper.bgmv_shrink.assert_not_called()
    wrapper.bgmv_expand_slice.assert_not_called()


def test_add_lora_embedding_falls_back_to_bgmv_during_graph_capture_on_310p() -> None:
    wrapper = _make_wrapper(is_prefill=True, device_type=AscendDeviceType._310P, capturing=True)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_not_called()
    wrapper.bgmv_expand.assert_called_once()


def test_in_graph_mode_reflects_stream_capture_state() -> None:
    wrapper = _make_wrapper()
    with patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), create=True):
        assert PunicaWrapperNPU._in_graph_mode(wrapper) is True
    with patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True):
        assert PunicaWrapperNPU._in_graph_mode(wrapper) is False


def test_in_graph_mode_returns_false_when_stream_query_unavailable() -> None:
    wrapper = _make_wrapper()
    broken_query = Mock(side_effect=RuntimeError("stream query unsupported"))
    with patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=broken_query), create=True):
        assert PunicaWrapperNPU._in_graph_mode(wrapper) is False


def test_add_shrink_and_expand_walk_slices_with_offsets() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    wrapper._apply_shrink = Mock()
    wrapper._apply_expand = Mock()
    x = torch.ones(2, 8)
    y = torch.zeros(2, 12)
    a = (torch.ones(1, 4, 8), torch.ones(1, 4, 8))
    b = (torch.ones(1, 4, 4), torch.ones(1, 8, 4))
    wrapper.add_shrink((torch.zeros(2, 4), torch.zeros(2, 4)), x, a, 0.25)
    wrapper.add_expand(y, (torch.ones(2, 4), torch.ones(2, 4)), b, (4, 8), offset_start=0)
    assert wrapper._apply_shrink.call_count == 2
    assert wrapper._apply_expand.call_args_list[0].args[3] == 0
    assert wrapper._apply_expand.call_args_list[1].args[3] == 4
    assert wrapper._apply_expand.call_args_list[1].args[4] == 8


def test_add_lora_embedding_casts_input_to_fp32() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 8, dtype=torch.float16)
    weights = torch.ones(2, 8, 8)
    wrapper.add_lora_embedding(y, x, weights)
    passed_x = wrapper.bgmv_expand.call_args.args[0]
    assert passed_x.dtype == torch.float32


def test_add_lora_embedding_prefill_uses_sgmv_expand() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=False)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_called_once()
    wrapper.bgmv_expand.assert_not_called()


def test_lora_linear_kernel_allocates_fp32_buffer_when_missing() -> None:
    wrapper = _make_wrapper()
    wrapper._lora_shrink_buffers = {}
    wrapper._max_num_batched_tokens = 8
    wrapper.add_shrink = Mock()
    wrapper.add_expand = Mock()
    x = torch.ones(3, 8)
    y = torch.zeros(3, 16)
    a = (torch.ones(2, 4, 8),)
    b = (torch.ones(2, 16, 4),)
    wrapper._lora_linear_kernel(y, x, a, b, 1.0, (16,))
    buffer = wrapper.add_shrink.call_args.args[0]
    assert len(buffer) == 1
    assert buffer[0].shape == (3, 4)
    assert buffer[0].dtype == torch.float32
    wrapper.add_expand.assert_called_once()


def test_add_lora_fused_moe_builds_graph_safe_combined_index() -> None:
    wrapper = _make_wrapper()
    max_loras, num_experts, rank, in_f, out_f = 2, 4, 8, 16, 32
    a = torch.ones(max_loras, num_experts, rank, in_f)
    b = torch.ones(max_loras, num_experts, out_f, rank)
    x = torch.ones(3, in_f)
    y = torch.zeros(3, out_f)
    mapping = torch.tensor([0, -1, 1])
    expert_ids = torch.tensor([1, 2, 3])
    adapter_enabled = torch.tensor([1, 1])
    wrapper.add_lora_fused_moe(
        y,
        x,
        (a,),
        (b,),
        expert_ids=expert_ids,
        adapter_enabled=adapter_enabled,
        token_lora_mapping=mapping,
        offset=5,
    )
    combined = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(combined, torch.tensor([1, -1, 7]))
    assert wrapper.bgmv_expand_slice.call_args.args[4:6] == (5, 32)
    assert wrapper.bgmv_expand_slice.call_args.kwargs["add_inputs"] is True


def test_add_lora_fused_moe_masks_disabled_adapter_rows() -> None:
    wrapper = _make_wrapper()
    a = torch.ones(2, 4, 2, 8)
    b = torch.ones(2, 4, 8, 2)
    wrapper.add_lora_fused_moe(
        torch.zeros(2, 8),
        torch.ones(2, 8),
        (a,),
        (b,),
        expert_ids=torch.tensor([1, 2]),
        adapter_enabled=torch.tensor([0, 1]),
        token_lora_mapping=torch.tensor([0, 1]),
    )
    combined = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(combined, torch.tensor([-1, 6]))


def test_add_lora_fused_moe_rejects_unexpanded_rows() -> None:
    wrapper = _make_wrapper()
    with pytest.raises(AssertionError, match="top_k_num=1"):
        wrapper.add_lora_fused_moe(
            torch.zeros(1, 4),
            torch.ones(1, 4),
            (torch.ones(1, 1, 2, 4),),
            (torch.ones(1, 1, 4, 2),),
            expert_ids=torch.tensor([0]),
            adapter_enabled=torch.tensor([1]),
            top_k_num=2,
        )


def test_add_lora_fused_moe_scales_shrink_buffer_by_routed_weight() -> None:
    wrapper = _make_wrapper()

    def _shrink(x, a, shrink_out, idx, scale):
        shrink_out.fill_(2.0)

    wrapper.bgmv_shrink.side_effect = _shrink
    a = torch.ones(1, 1, 2, 4)
    b = torch.ones(1, 1, 4, 2)
    wrapper.add_lora_fused_moe(
        torch.zeros(2, 4),
        torch.ones(2, 4),
        (a,),
        (b,),
        expert_ids=torch.tensor([0, 0]),
        adapter_enabled=torch.tensor([1]),
        token_lora_mapping=torch.tensor([0, 0]),
        mul_routed_weight=True,
        topk_weights=torch.tensor([0.5, 1.5]),
    )
    delta = wrapper.bgmv_expand_slice.call_args.args[0]
    torch.testing.assert_close(delta, torch.tensor([[1.0, 1.0], [3.0, 3.0]]))


def test_add_lora_logits_uses_sampler_indices() -> None:
    wrapper = _make_wrapper()
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    a = torch.ones(3, 4, 4)
    b = torch.ones(3, 8, 4)
    wrapper.add_lora_logits(y, x, a, b, 0.5)
    assert torch.equal(wrapper.bgmv_shrink.call_args.args[3], torch.tensor([1, 0]))
    wrapper.bgmv_expand.assert_called_once()


def test_punica_wrapper_is_collected_from_global_registry() -> None:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType.A2,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=16,
                max_loras=1,
                fully_sharded_loras=False,
                lora_dtype=torch.bfloat16,
            ),
        )

    wrapper_id = wrapper._wrapper_id
    wrapper_ref = weakref.ref(wrapper)
    mask_ref = weakref.ref(wrapper._single_lora_mask)
    assert lora_ops._LORA_WRAPPERS.get(wrapper_id) is wrapper

    del wrapper
    gc.collect()

    assert wrapper_ref() is None
    assert mask_ref() is None
    assert wrapper_id not in lora_ops._LORA_WRAPPERS


def test_lora_linear_raises_runtime_error_for_collected_wrapper() -> None:
    y = torch.zeros(2, 4, dtype=torch.bfloat16)
    x = torch.zeros(2, 4, dtype=torch.bfloat16)
    a = [torch.zeros(1, 1, 2, 4, dtype=torch.bfloat16)]
    b = [torch.zeros(1, 1, 4, 2, dtype=torch.bfloat16)]
    with pytest.raises(RuntimeError, match="no longer registered"):
        lora_ops.lora_linear(-1, y, x, a, b, 1.0, [4], None, None, True)


def test_lora_linear_raises_runtime_error_for_stale_wrapper_id() -> None:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType.A2,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=16,
                max_loras=1,
                fully_sharded_loras=False,
                lora_dtype=torch.bfloat16,
            ),
        )

    wrapper_id = wrapper._wrapper_id
    wrapper_ref = weakref.ref(wrapper)
    assert lora_ops._LORA_WRAPPERS.get(wrapper_id) is wrapper

    del wrapper
    gc.collect()

    assert wrapper_ref() is None
    assert wrapper_id not in lora_ops._LORA_WRAPPERS

    y = torch.zeros(2, 4, dtype=torch.bfloat16)
    x = torch.zeros(2, 4, dtype=torch.bfloat16)
    a = [torch.zeros(1, 1, 2, 4, dtype=torch.bfloat16)]
    b = [torch.zeros(1, 1, 4, 2, dtype=torch.bfloat16)]
    with pytest.raises(RuntimeError, match=rf"wrapper id {wrapper_id} is no longer registered"):
        lora_ops.lora_linear(wrapper_id, y, x, a, b, 1.0, [4], None, None, True)


def test_use_sgmv_returns_false_without_custom_lora_ops() -> None:
    wrapper = _make_wrapper(is_prefill=True, device_type=AscendDeviceType.A5)
    wrapper._use_custom_lora_ops = False
    assert wrapper._use_sgmv() is False


def test_add_lora_logits_without_custom_ops_uses_bgmv_when_out_smaller_than_rank() -> None:
    wrapper = _make_wrapper()
    wrapper._use_custom_lora_ops = False
    y = torch.zeros(2, 2)
    x = torch.ones(2, 4)
    a = torch.ones(3, 4, 4)
    b = torch.ones(3, 2, 4)
    wrapper.add_lora_logits(y, x, a, b, 0.5)
    assert torch.equal(wrapper.bgmv_shrink.call_args.args[3], torch.tensor([1, 0]))
    wrapper.bgmv_expand.assert_called_once()


def test_apply_expand_keeps_custom_ops_for_aligned_bf16_slices_on_a3() -> None:
    wrapper = _make_wrapper(is_prefill=False, no_lora=False, device_type=AscendDeviceType.A3)
    wrapper._use_custom_lora_ops = True
    y = torch.zeros(2, 336, dtype=torch.bfloat16)
    x = torch.ones(2, 16, dtype=torch.float32)
    w = torch.ones(2, 1, 320, 16, dtype=torch.bfloat16)
    # 336 % 16 == 0, offset=0 % 16 == 0, size=320 % 16 == 0, 320 >= 16 -> custom path
    wrapper._apply_expand(y, x, w, y_offset=0, y_slice_size=320, add_inputs=True)
    wrapper.bgmv_expand_slice.assert_called_once()


@pytest.mark.parametrize(
    ("rank", "total_dim", "offset", "slice_size"),
    [
        (16, 336, 320, 4),  # slice_size < rank & non-16-aligned size
        (8, 336, 324, 12),  # slice_size >= rank, non-16-aligned offset & size
        (16, 1, 0, 1),  # shared_expert_gate [1] < rank
    ],
)
def test_apply_expand_falls_back_to_torch_for_small_or_unaligned_bf16_slices(
    rank: int, total_dim: int, offset: int, slice_size: int
) -> None:
    wrapper = _make_wrapper(is_prefill=False, no_lora=False, device_type=AscendDeviceType.A3)
    wrapper._use_custom_lora_ops = True
    wrapper._token_lora_indices = torch.tensor([0, -1])
    y = torch.full((2, total_dim), 3.0, dtype=torch.bfloat16)
    x = torch.full((2, rank), 2.0, dtype=torch.float32)
    w = torch.full((2, 1, slice_size, rank), 0.5, dtype=torch.bfloat16)

    wrapper._apply_expand(y, x, w, y_offset=offset, y_slice_size=slice_size, add_inputs=True)
    wrapper.bgmv_expand_slice.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()
    expected_row0 = 3.0 + 2.0 * 0.5 * rank
    torch.testing.assert_close(
        y[0, offset : offset + slice_size], torch.full((slice_size,), expected_row0, dtype=torch.bfloat16)
    )
    torch.testing.assert_close(y[1], torch.full((total_dim,), 3.0, dtype=torch.bfloat16))


def test_apply_expand_fallback_skips_when_prefill_no_lora() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=True, device_type=AscendDeviceType.A3)
    wrapper._use_custom_lora_ops = True
    wrapper._token_lora_indices = torch.tensor([0, 0])
    y = torch.ones(2, 1, dtype=torch.bfloat16)
    x = torch.ones(2, 16, dtype=torch.float32)
    w = torch.ones(2, 1, 1, 16, dtype=torch.bfloat16)

    wrapper._apply_expand(y, x, w, y_offset=0, y_slice_size=1, add_inputs=True)
    wrapper.sgmv_expand_slice.assert_not_called()
    torch.testing.assert_close(y, torch.ones(2, 1, dtype=torch.bfloat16))


def test_add_lora_fused_moe_without_custom_ops_uses_gmm_and_ignores_local_no_lora() -> None:
    wrapper = _make_wrapper(no_lora=True, device_type=AscendDeviceType.A5, capturing=False)
    wrapper._use_custom_lora_ops = False
    a = torch.ones(2, 2, 2, 4)
    b = torch.full((2, 2, 4, 2), 2.0)
    x = torch.ones(3, 4)
    y = torch.ones(3, 4)
    group_list = torch.tensor([1, 2])
    gmm_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []

    def _fake_gmm(*, x, weight, split_item, group_list_type, group_type, group_list):
        del split_item, group_type
        x_in = x[0]
        w_in = weight[0]
        gmm_calls.append((x_in.clone(), w_in.clone(), group_list.clone(), group_list_type))
        counts = group_list.tolist()
        outs = []
        row = 0
        for exp_idx, cnt in enumerate(counts):
            if cnt > 0:
                outs.append(x_in[row : row + cnt] @ w_in[exp_idx])
                row += cnt
        return [torch.cat(outs, dim=0) if outs else x_in.new_zeros((0, w_in.shape[-1]))]

    fake_torch_npu = SimpleNamespace(npu_grouped_matmul=Mock(side_effect=_fake_gmm))
    with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
        wrapper.add_lora_fused_moe(
            y,
            x,
            (a,),
            (b,),
            expert_ids=torch.tensor([0, 1, 1]),
            adapter_enabled=torch.tensor([1, 0]),
            token_lora_mapping=torch.tensor([0, -1, 1]),
            topk_weights=torch.tensor([0.5, 1.0, 2.0]),
            mul_routed_weight=True,
            group_list=group_list,
            group_list_type=1,
        )

    assert len(gmm_calls) == 4
    assert gmm_calls[0][3] == 1
    # Row 0: x=[1,1,1,1], shrink=4*[1,1]=[4,4], *0.5=[2,2], expand=4*2=8 -> y=1+8=9.
    torch.testing.assert_close(y[0], torch.full((4,), 9.0))
    torch.testing.assert_close(y[1:], torch.ones(2, 4))


def test_add_lora_fused_moe_without_custom_ops_falls_back_to_chunked() -> None:
    wrapper = _make_wrapper(no_lora=True, device_type=AscendDeviceType.A5)
    wrapper._use_custom_lora_ops = False
    a = torch.tensor(
        [
            [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
            [[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], [[0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 2.0]]],
        ]
    )
    b = torch.ones(2, 2, 4, 2)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [1.0, 1.0, 1.0, 1.0]])
    y = torch.zeros(3, 6)
    wrapper.add_lora_fused_moe(
        y,
        x,
        (a,),
        (b,),
        expert_ids=torch.tensor([0, 1, 1]),
        adapter_enabled=torch.tensor([1, 1]),
        token_lora_mapping=torch.tensor([0, -1, 1]),
        topk_weights=torch.tensor([0.5, 1.0, 2.0]),
        mul_routed_weight=True,
        offset=2,
        group_list=None,
    )
    # Row 0: slot 0, expert 0 -> [1, 2] * 0.5 = [0.5, 1.0], expand sum = 1.5 into y[:, 2:6].
    # Row 1: masked (-1) -> all zeros.
    # Row 2: slot 1, expert 1 -> [2, 2] * 2.0 = [4.0, 4.0], expand sum = 8.0 into y[:, 2:6].
    expected = torch.tensor(
        [
            [0.0, 0.0, 1.5, 1.5, 1.5, 1.5],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 8.0, 8.0, 8.0, 8.0],
        ]
    )
    torch.testing.assert_close(y, expected)
