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
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.lora.ops import torch_ops

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU


def _make_wrapper(
    *,
    is_prefill=False,
    no_lora=False,
    use_torch_ops=False,
    capturing=False,
) -> PunicaWrapperNPU:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = no_lora
    wrapper._use_torch_ops = use_torch_ops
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
        (AscendDeviceType.A2, 128, True),
        (AscendDeviceType.A2, 256, True),
        (AscendDeviceType.A2, 16, False),
        (AscendDeviceType.A3, 8, False),
        (AscendDeviceType.A3, 128, True),
        (AscendDeviceType.A3, 256, True),
    ],
)
@pytest.mark.parametrize(
    ("is_prefill", "capturing", "torch_route", "custom_route"),
    [
        (False, False, "decode", "decode"),
        (False, True, "decode", "decode"),
        (True, False, "prefill", "prefill"),
        (True, True, "decode", "prefill"),
    ],
)
def test_punica_init_selects_backend_and_capture_dispatch(
    device_type, max_lora_rank, expect_torch_ops, is_prefill, capturing, torch_route, custom_route
) -> None:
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
    backend = torch_ops if expect_torch_ops else lora_ops
    assert wrapper.bgmv_shrink is backend.bgmv_shrink
    assert wrapper.bgmv_expand_slice is backend.bgmv_expand_slice
    assert wrapper.sgmv_shrink is backend.sgmv_shrink
    assert wrapper.sgmv_expand_slice is backend.sgmv_expand_slice
    wrapper.is_prefill = is_prefill
    expected_route = torch_route if expect_torch_ops else custom_route
    with (
        patch.object(wrapper, "_in_graph_mode", return_value=capturing),
        patch.object(wrapper, "_shrink_prefill") as prefill,
        patch.object(wrapper, "_shrink_decode") as decode,
    ):
        wrapper._apply_shrink(torch.zeros(2, 8), torch.ones(2, 4), torch.ones(2, 8, 4), 1.0)
    routes = {"prefill": prefill, "decode": decode}
    routes[expected_route].assert_called_once()
    routes["decode" if expected_route == "prefill" else "prefill"].assert_not_called()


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
    wrapper = _make_wrapper()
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


def test_delta_scratch_reuses_capacity_and_clears_previous_adapter_values() -> None:
    wrapper = _make_wrapper()
    wrapper._max_num_batched_tokens = 8
    wrapper._lora_delta_buffers = {}
    device = torch.device("cpu")
    first = wrapper.get_lora_delta_buffer(3, 4, torch.bfloat16, device)
    first.fill_(7)
    for tokens in (1, 8, 0, 3):
        delta = wrapper.get_lora_delta_buffer(tokens, 4, torch.bfloat16, device)
        assert delta.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
        assert delta.shape == (tokens, 4)
        assert torch.count_nonzero(delta) == 0
        delta.fill_(9)


def test_delta_scratch_keeps_widths_and_dtypes_independent() -> None:
    wrapper = _make_wrapper()
    wrapper._max_num_batched_tokens = 8
    wrapper._lora_delta_buffers = {}
    device = torch.device("cpu")
    first = wrapper.get_lora_delta_buffer(3, 4, torch.bfloat16, device)
    first.fill_(7)
    for width, dtype in ((8, torch.bfloat16), (4, torch.float16)):
        delta = wrapper.get_lora_delta_buffer(3, width, dtype, device)
        assert delta.dtype == dtype and delta.shape == (3, width)
        assert torch.count_nonzero(delta) == 0
        delta.fill_(9)
        torch.testing.assert_close(first, torch.full_like(first, 7))


def test_delta_scratch_grows_for_larger_padded_batches() -> None:
    wrapper = _make_wrapper()
    wrapper._max_num_batched_tokens = 8
    wrapper._lora_delta_buffers = {}
    device = torch.device("cpu")
    first = wrapper.get_lora_delta_buffer(8, 4, torch.bfloat16, device)
    first.fill_(7)
    grown = wrapper.get_lora_delta_buffer(16, 4, torch.bfloat16, device)
    assert grown.shape == (16, 4)
    assert torch.count_nonzero(grown) == 0
    torch.testing.assert_close(first, torch.full_like(first, 7))
    grown.fill_(9)
    reused = wrapper.get_lora_delta_buffer(8, 4, torch.bfloat16, device)
    assert reused.data_ptr() == grown.data_ptr()
    assert torch.count_nonzero(reused) == 0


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


def test_torch_prefill_falls_back_to_bgmv_during_graph_capture() -> None:
    wrapper = _make_wrapper(is_prefill=True, use_torch_ops=True, capturing=True)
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


def test_torch_prefill_keeps_sgmv_when_eager() -> None:
    wrapper = _make_wrapper(is_prefill=True, use_torch_ops=True, capturing=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_called_once()
    wrapper.sgmv_expand_slice.assert_called_once()
    wrapper.bgmv_shrink.assert_not_called()
    wrapper.bgmv_expand_slice.assert_not_called()


def test_torch_lora_embedding_falls_back_to_bgmv_during_graph_capture() -> None:
    wrapper = _make_wrapper(is_prefill=True, use_torch_ops=True, capturing=True)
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


def _make_expand_wrapper(*, is_prefill=False, no_lora=False) -> PunicaWrapperNPU:
    wrapper = _make_wrapper(is_prefill=is_prefill, no_lora=no_lora)
    wrapper._uses_ascend_lora_ops = True
    if not no_lora:
        wrapper._token_lora_indices = torch.tensor([0, -1], dtype=torch.int64)
    return wrapper


@pytest.mark.parametrize(
    ("output_slices", "rank", "expect_fallback_slices", "is_prefill"),
    [
        ((256, 4, 12), 16, [False, True, True], False),
        ((256, 4, 12), 16, [False, True, True], True),
        ((8, 8), 16, [True, True], False),
        ((8, 8), 8, [True, True], False),
        ((1,), 8, [True], False),
    ],
)
def test_apply_expand_falls_back_for_small_and_unaligned_slices(
    output_slices: tuple[int, ...],
    rank: int,
    expect_fallback_slices: list[bool],
    is_prefill: bool,
) -> None:
    wrapper = _make_expand_wrapper(is_prefill=is_prefill)
    wrapper._seq_start_locs = torch.tensor([0, 1], dtype=torch.int64)
    wrapper._seq_lengths = torch.tensor([1, 1], dtype=torch.int64)
    wrapper._lora_indices_per_batch = torch.tensor([0, -1], dtype=torch.int64)
    wrapper.batch_size = 2
    wrapper.token_nums = 2

    y = torch.zeros((2, sum(output_slices)), dtype=torch.bfloat16)
    x = torch.randn((2, rank), dtype=torch.float32)
    offset = 0
    for slice_size, expect_fb in zip(output_slices, expect_fallback_slices):
        w_t_all = torch.randn((1, slice_size, rank), dtype=torch.bfloat16)
        wrapper.bgmv_expand_slice.reset_mock()
        wrapper.sgmv_expand_slice.reset_mock()
        wrapper._apply_expand(y, x, w_t_all, offset, slice_size, add_inputs=True)
        if expect_fb:
            wrapper.bgmv_expand_slice.assert_not_called()
            wrapper.sgmv_expand_slice.assert_not_called()
            expected = (x[0:1].float() @ w_t_all[0].float().t()).to(torch.bfloat16)
            torch.testing.assert_close(y[0:1, offset : offset + slice_size], expected, atol=1e-2, rtol=1e-2)
            assert torch.equal(y[1:2, offset : offset + slice_size], torch.zeros((1, slice_size), dtype=torch.bfloat16))
        else:
            called = wrapper.sgmv_expand_slice if is_prefill else wrapper.bgmv_expand_slice
            called.assert_called_once()
        offset += slice_size


def test_apply_expand_fallback_preserves_decode_graph_under_no_lora() -> None:
    y = torch.zeros((2, 1), dtype=torch.bfloat16)
    x = torch.randn((2, 8), dtype=torch.float32)
    w_t_all = torch.randn((1, 1, 8), dtype=torch.bfloat16)

    with patch.object(PunicaWrapperNPU, "_expand_slice_fallback") as mock_fallback:
        prefill = _make_expand_wrapper(is_prefill=True, no_lora=True)
        prefill._apply_expand(y, x, w_t_all, 0, 1, add_inputs=True)
        mock_fallback.assert_not_called()

        decode = _make_expand_wrapper(no_lora=True)
        decode._apply_expand(y, x, w_t_all, 0, 1, add_inputs=True)
        mock_fallback.assert_called_once()

        y_untouched = torch.full((2, 4), 3.0, dtype=torch.bfloat16)
        prefill._apply_expand(y_untouched, x, w_t_all, 1, 2, add_inputs=False)
        assert torch.equal(y_untouched, torch.full((2, 4), 3.0, dtype=torch.bfloat16))
        mock_fallback.assert_called_once()


@pytest.mark.parametrize(
    "case",
    ["valid", "x_bf16", "w_dtype_mismatch", "y_non_contig", "x_non_contig", "w_non_contig"],
)
def test_apply_expand_guards_dtype_and_contiguity(case: str) -> None:
    wrapper = _make_expand_wrapper()

    full_y = torch.full((2, 32), 2.0, dtype=torch.bfloat16)
    y = full_y[:, :16] if case == "y_non_contig" else torch.full((2, 16), 2.0, dtype=torch.bfloat16)
    x = torch.randn((2, 16), dtype=torch.float32)[:, :8]
    if case == "x_bf16":
        x = x.to(torch.bfloat16)
    if case != "x_non_contig":
        x = x.contiguous()
    w_dtype = torch.float16 if case == "w_dtype_mismatch" else torch.bfloat16
    full_w = torch.randn((2, 32, 8), dtype=w_dtype)
    w_t_all = full_w[:, :16, :] if case == "w_non_contig" else full_w[:, :16, :].contiguous()
    if case == "w_non_contig":
        assert not w_t_all.is_contiguous()

    y_before = y.clone()
    wrapper._apply_expand(y, x, w_t_all, 0, 16, add_inputs=True)
    if case == "valid":
        wrapper.bgmv_expand_slice.assert_called_once()
        return

    wrapper.bgmv_expand_slice.assert_not_called()
    expected_row0 = (y_before[0:1].float() + x[0:1].float() @ w_t_all[0].float().t()).to(torch.bfloat16)
    torch.testing.assert_close(y[0:1], expected_row0, atol=0.0, rtol=0.0)
    assert torch.equal(y[1:2], y_before[1:2])
    if case == "y_non_contig":
        assert torch.equal(full_y[:, 16:], torch.full((2, 16), 2.0, dtype=torch.bfloat16))


def test_apply_expand_fallback_preserves_fp32_cancellation_and_inactive_rows() -> None:
    wrapper = _make_expand_wrapper()

    # Row 0 exercises BF16 cancellation: casting x to BF16 before matmul would
    # round 1.001953125 to 1.0 and collapse the dot product to 0.0.
    x = torch.zeros((2, 8), dtype=torch.float32)
    x[0, 0] = 1.001953125
    x[0, 1] = 1.0
    x[1, :] = float("inf")
    w_t_all = torch.zeros((1, 1, 1, 8), dtype=torch.bfloat16)
    w_t_all[0, 0, 0, 0] = 1.0
    w_t_all[0, 0, 0, 1] = -1.0

    for add_inputs, initial in ((True, 0.0), (False, 11.0)):
        y = torch.tensor([[initial, 5.0], [7.0, 9.0]], dtype=torch.bfloat16)
        wrapper._apply_expand(y, x, w_t_all, 0, 1, add_inputs=add_inputs)
        wrapper.bgmv_expand_slice.assert_not_called()
        assert y[0, 0].item() == pytest.approx(0.001953125, abs=0.0)
        assert y[0, 1].item() == 5.0
        assert torch.equal(y[1], torch.tensor([7.0, 9.0], dtype=torch.bfloat16))


def test_lora_linear_matmul_fp16_overflow_avoids_inactive_and_cross_slice_nan() -> None:
    wrapper = _make_wrapper(is_prefill=False, no_lora=False)
    wrapper._single_lora_mask = torch.tensor([[1.0], [0.0]], dtype=torch.float16)

    # Row 1 (inactive) overflows FP16 shrink (4096 * 16 = 65536 -> inf);
    # masked_fill_ must zero it without producing inf * 0 = NaN across all 3 paths.
    x = torch.zeros((2, 4096), dtype=torch.float16)
    x[0, :4] = 1.0
    x[1, :] = 16.0
    a_single = torch.ones((1, 1, 8, 4096), dtype=torch.float16)
    b_single = torch.full((1, 1, 16, 8), 0.25, dtype=torch.float16)

    # 1. Single-slice branch
    y1 = torch.full((2, 16), 3.0, dtype=torch.float16)
    wrapper._lora_linear_matmul(y1, x, [a_single], [b_single], 1.0, [16], None, None, add_inputs=True)
    assert torch.equal(y1[1], torch.full((16,), 3.0, dtype=torch.float16))
    assert torch.allclose(y1[0], torch.full((16,), 11.0, dtype=torch.float16))

    # 2. Packed multi-slice branch
    packed_a = torch.ones((1, 1, 16, 4096), dtype=torch.float16)
    packed_b = torch.zeros((1, 1, 16, 20), dtype=torch.float16)
    packed_b[0, 0, :8, :16] = 0.25
    packed_b[0, 0, 8:, 16:] = 0.5
    y2 = torch.full((2, 20), 2.0, dtype=torch.float16)
    wrapper._lora_linear_matmul(
        y2, x, [a_single, a_single], [b_single, b_single[:, :, :4]], 1.0, [16, 4], packed_a, packed_b, add_inputs=True
    )
    assert torch.equal(y2[1], torch.full((20,), 2.0, dtype=torch.float16))
    assert torch.isfinite(y2).all()

    # 3. Active-row intermediate FP16 shrink overflow (4096 * 16 = 65536 > 65504)
    # whose final delta fits in FP16 (8 * 65536 * (1/32) = 16384): FP32 accumulation
    # must keep the active slice finite and exact across both single-slice and
    # unpacked multi-slice paths without leaking into inactive rows or sibling slices.
    x_ov = torch.full((2, 4096), 16.0, dtype=torch.float16)
    a0 = torch.ones((1, 1, 8, 4096), dtype=torch.float16)
    a1 = torch.zeros((1, 1, 8, 4096), dtype=torch.float16)
    a1[0, 0, :, 0] = 0.25
    a2 = torch.zeros((1, 1, 8, 4096), dtype=torch.float16)
    a2[0, 0, :, 0] = 0.5
    b0 = torch.full((1, 1, 16, 8), 1.0 / 32.0, dtype=torch.float16)
    b1 = torch.full((1, 1, 4, 8), 0.25, dtype=torch.float16)
    b2 = torch.full((1, 1, 12, 8), 0.25, dtype=torch.float16)

    y_single_ov = torch.full((2, 16), 1.0, dtype=torch.float16)
    wrapper._lora_linear_matmul(y_single_ov, x_ov, [a0], [b0], 1.0, [16], None, None, add_inputs=True)
    assert torch.isfinite(y_single_ov).all()
    assert torch.allclose(y_single_ov[0], torch.full((16,), 16385.0, dtype=torch.float16), atol=16.0)
    assert torch.equal(y_single_ov[1], torch.full((16,), 1.0, dtype=torch.float16))

    y3 = torch.full((2, 32), 1.0, dtype=torch.float16)
    wrapper._lora_linear_matmul(y3, x_ov, [a0, a1, a2], [b0, b1, b2], 1.0, [16, 4, 12], None, None, add_inputs=True)
    assert torch.isfinite(y3).all()
    assert torch.equal(y3[1], torch.full((32,), 1.0, dtype=torch.float16))
    assert torch.allclose(y3[0, :16], torch.full((16,), 16385.0, dtype=torch.float16), atol=16.0)
    assert torch.allclose(y3[0, 16:20], torch.full((4,), 9.0, dtype=torch.float16))
    assert torch.allclose(y3[0, 20:32], torch.full((12,), 17.0, dtype=torch.float16))


def test_expand_slice_fallback_chunks_large_batches_for_memory_bound(monkeypatch) -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=False)
    wrapper._token_lora_indices = torch.tensor([0, -1, 1, 0, -1, 1], dtype=torch.long)
    # 4 * 2 = 8 elems/token -> cap of 16 forces 3 chunks of 2 tokens each.
    monkeypatch.setattr(wrapper, "_EXPAND_FALLBACK_MAX_WEIGHT_ELEMS", 16)

    x = torch.arange(1, 13, dtype=torch.float32).reshape(6, 2)
    w_t_all = torch.zeros((2, 1, 6, 2), dtype=torch.bfloat16)
    w_t_all[0, 0, :4, :] = 1.0
    w_t_all[1, 0, :4, :] = 2.0

    bmm_batch_sizes: list[int] = []
    real_bmm = torch.bmm

    def _recording_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        bmm_batch_sizes.append(a.shape[0])
        return real_bmm(a, b)

    monkeypatch.setattr(torch, "bmm", _recording_bmm)

    sentinel = torch.full((6,), 5.0, dtype=torch.bfloat16)
    for add_inputs, row0, row2 in ((False, 3.0, 22.0), (True, 8.0, 27.0)):
        bmm_batch_sizes.clear()
        y = torch.full((6, 6), 5.0, dtype=torch.bfloat16)
        wrapper._expand_slice_fallback(y, x, w_t_all, y_offset=1, y_slice_size=4, add_inputs=add_inputs)
        assert bmm_batch_sizes == [2, 2, 2]
        assert torch.equal(y[1], sentinel)
        assert torch.equal(y[4], sentinel)
        assert torch.equal(y[0, 1:5], torch.full((4,), row0, dtype=torch.bfloat16))
        assert torch.equal(y[2, 1:5], torch.full((4,), row2, dtype=torch.bfloat16))
        assert torch.equal(y[:, 0], sentinel)
        assert torch.equal(y[:, 5], sentinel)


def test_add_lora_linear_torch_ops_fp16_high_rank_and_zero_tokens() -> None:
    from vllm.lora.ops import torch_ops as torch_lora_ops

    wrapper = _make_wrapper(is_prefill=False, no_lora=False, use_torch_ops=True)
    wrapper._uses_ascend_lora_ops = False
    wrapper._single_lora_slot = False
    wrapper._single_lora_mask = None
    wrapper._lora_shrink_buffers = {}
    wrapper._max_num_batched_tokens = 4
    wrapper._token_lora_indices = torch.tensor([0, 1, -1], dtype=torch.long)
    wrapper.indices_len = [3, 3, 3, 3]
    wrapper.bgmv_shrink = torch_lora_ops.bgmv_shrink
    wrapper.bgmv_expand_slice = Mock(side_effect=AssertionError("FP16 expand must use FP32 fallback"))
    wrapper._wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wrapper._wrapper_id] = wrapper

    # High-rank (128) multi-adapter FP16 path: shrink = 4096 * 16 = 65536 (> FP16 max 65504),
    # final delta = 128 * 65536 * (1/512) = 16384 (fits in FP16).
    x = torch.full((3, 4096), 16.0, dtype=torch.float16)
    lora_a = torch.zeros((2, 1, 128, 4096), dtype=torch.float16)
    lora_a[0, 0].fill_(1.0)
    lora_a[1, 0, :, :4].fill_(0.5)
    lora_b = torch.zeros((2, 1, 16, 128), dtype=torch.float16)
    lora_b[0, 0].fill_(1.0 / 512.0)
    lora_b[1, 0].fill_(1.0 / 128.0)

    y = torch.full((3, 16), 16.0, dtype=torch.float16)
    try:
        wrapper.add_lora_linear(y, x, (lora_a,), (lora_b,), 1.0, (16,))
    finally:
        lora_ops._LORA_WRAPPERS.pop(wrapper._wrapper_id, None)
    assert torch.isfinite(y).all()
    assert torch.equal(y[0], torch.full((16,), 16400.0, dtype=torch.float16))
    assert torch.equal(y[1], torch.full((16,), 48.0, dtype=torch.float16))
    assert torch.equal(y[2], torch.full((16,), 16.0, dtype=torch.float16))

    # Zero-token early return prevents empty batches from invoking custom-op shrink/expand.
    empty_wrapper = _make_wrapper(is_prefill=False, no_lora=False, use_torch_ops=False)
    empty_wrapper._uses_ascend_lora_ops = True
    empty_input = torch.empty((0, 16), dtype=torch.bfloat16)
    empty_buffer = (torch.empty((0, 8), dtype=torch.float32),)
    empty_wrapper.add_shrink(empty_buffer, empty_input, (torch.empty((1, 1, 8, 16), dtype=torch.bfloat16),), 1.0)
    empty_wrapper.add_expand(empty_input, empty_buffer, (torch.empty((1, 1, 16, 8), dtype=torch.bfloat16),), (16,))
    empty_wrapper.bgmv_shrink.assert_not_called()
    empty_wrapper.bgmv_expand_slice.assert_not_called()
