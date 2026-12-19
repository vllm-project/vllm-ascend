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
    device_type: AscendDeviceType | None = None,
) -> PunicaWrapperNPU:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = no_lora
    wrapper._use_torch_ops = use_torch_ops
    wrapper.ascend_device_type = AscendDeviceType.A3 if device_type is None else device_type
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
    wrapper.add_lora_embedding(y, x, weights)
    wrapper.sgmv_shrink.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()
    wrapper.sgmv_expand.assert_not_called()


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


@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.float32, torch.bfloat16), (torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)],
)
def test_dtype_guard_aligns_shrink_expand_embedding_and_logits(
    is_prefill: bool, act_dtype: torch.dtype, weight_dtype: torch.dtype
) -> None:
    wrapper = _make_wrapper(is_prefill=is_prefill)
    seen: list[tuple[torch.dtype, torch.dtype]] = []

    def _shrink(inp, w, out, *a, **k) -> None:
        assert inp.dtype == w.dtype and out.dtype == torch.float32
        seen.append((inp.dtype, w.dtype))
        out.fill_(2.0)

    def _expand(inp, w, out, *a, **k) -> None:
        assert inp.dtype == torch.float32 and out.dtype == w.dtype
        seen.append((out.dtype, w.dtype))
        out += 1.5

    def _expand_s(inp, w, out, *a, **k) -> None:
        _expand(inp, w, out[:, a[-3] : a[-3] + a[-2]])

    for p in ("sgmv", "bgmv"):
        setattr(wrapper, f"{p}_shrink", Mock(side_effect=_shrink))
        setattr(wrapper, f"{p}_expand", Mock(side_effect=_expand))
        setattr(wrapper, f"{p}_expand_slice", Mock(side_effect=_expand_s))

    buf, x, w_a = (
        torch.zeros(2, 4, dtype=torch.float32),
        torch.ones(2, 8, dtype=act_dtype),
        torch.ones(2, 4, 8, dtype=weight_dtype),
    )
    wrapper._apply_shrink(buf, x, w_a, 0.5)
    for add_in in (True, False):
        y, exp = torch.full((2, 6), 2.0, dtype=act_dtype), torch.full((2, 6), 2.0, dtype=act_dtype)
        wrapper._apply_expand(y, buf, torch.ones(2, 4, 4, dtype=weight_dtype), 1, 4, add_inputs=add_in)
        exp[:, 1:5] = 3.5 if add_in else 1.5
        assert y.dtype == act_dtype and torch.allclose(y, exp)

    for fn, args in (
        (wrapper.add_lora_embedding, (torch.ones(2, 4, dtype=act_dtype), torch.ones(2, 8, 4, dtype=weight_dtype))),
        (wrapper.add_lora_logits, (x, w_a, torch.ones(2, 8, 4, dtype=weight_dtype), 0.5)),
    ):
        out_y = torch.ones(2, 8, dtype=act_dtype)
        fn(out_y, *args)
        torch.testing.assert_close(out_y, torch.full((2, 8), 2.5, dtype=act_dtype))
    assert seen == [(weight_dtype, weight_dtype)] * 6


def _mixed_batch_wrapper(is_prefill: bool) -> PunicaWrapperNPU:
    wrapper = _make_wrapper(is_prefill=is_prefill)
    wrapper.__dict__.update(
        batch_size=3,
        max_length=2,
        token_nums=4,
        indices_len=[4, 4, 3, 3],
        _seq_start_locs=torch.tensor([0, 2, 3, 4], dtype=torch.int32),
        _seq_lengths=torch.tensor([2, 1, 1], dtype=torch.int32),
        _lora_indices_per_batch=torch.tensor([0, -1, 1], dtype=torch.int32),
        _token_lora_indices=torch.tensor([0, 0, -1, 1], dtype=torch.int64),
    )
    return wrapper


@pytest.mark.parametrize("is_prefill", [False, True])
def test_lora_linear_and_fused_moe_cross_dtype_math(is_prefill: bool) -> None:
    wrapper = _mixed_batch_wrapper(is_prefill)
    wrapper.__dict__.update(
        _single_lora_slot=False,
        _single_lora_mask=None,
        _lora_shrink_buffers={},
        _lora_triton_workspaces={},
        _max_num_batched_tokens=8,
    )

    def _checked(fn, idx: int):
        def _call(*args, **kwargs):
            assert args[idx].dtype in (torch.half, torch.bfloat16)
            return fn(*args, **kwargs)

        return _call

    for p in ("bgmv", "sgmv"):
        setattr(wrapper, f"{p}_shrink", _checked(getattr(torch_ops, f"{p}_shrink"), 0))
        setattr(wrapper, f"{p}_expand_slice", _checked(getattr(torch_ops, f"{p}_expand_slice"), 2))

    torch.manual_seed(42)
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    a, b = torch.randn(2, 1, 4, 8, dtype=torch.bfloat16), torch.randn(2, 1, 6, 4, dtype=torch.bfloat16)
    y_base = torch.randn(4, 6, dtype=torch.float32)
    y, y_ref = y_base.clone(), y_base.clone()
    wrapper._lora_linear_kernel(y, x, (a,), (b,), 0.5, (6,))
    for row, slot in enumerate(wrapper._token_lora_indices.tolist()):
        if slot >= 0:
            y_ref[row] += (((x[row].float() @ a[slot, 0].float().T) * 0.5) @ b[slot, 0].float().T).bfloat16().float()
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=2e-2)

    if not is_prefill:
        am, bm = torch.randn(2, 2, 4, 4, dtype=torch.bfloat16), torch.randn(2, 2, 6, 4, dtype=torch.bfloat16)
        xm, ym_base = torch.randn(4, 4, dtype=torch.float16), torch.randn(4, 6, dtype=torch.float16)
        ym, eids, mp = ym_base.clone(), torch.tensor([0, 1, 0, 1]), torch.tensor([0, 1, -1, 0])
        wrapper.add_lora_fused_moe(
            ym, xm, (am,), (bm,), expert_ids=eids, adapter_enabled=torch.tensor([1, 1]), token_lora_mapping=mp
        )
        ym_ref = ym_base.float()
        for r in range(4):
            if mp[r] >= 0:
                ym_ref[r] += (xm[r].bfloat16().float() @ am[mp[r], eids[r]].float().T) @ bm[mp[r], eids[r]].float().T
        assert ym.dtype == torch.float16
        torch.testing.assert_close(ym.float(), ym_ref, atol=2e-2, rtol=2e-2)


def test_add_lora_fused_moe_shared_loras_matches_dense_reference() -> None:
    wrapper = _make_wrapper()
    wrapper.bgmv_shrink = torch_ops.bgmv_shrink
    wrapper.bgmv_expand_slice = torch_ops.bgmv_expand_slice

    torch.manual_seed(7)
    max_loras, num_experts, rank, hidden, inter = 2, 4, 3, 6, 5
    x = torch.randn(4, hidden, dtype=torch.bfloat16)
    eids = torch.tensor([0, 2, 3, 1], dtype=torch.long)
    mapping = torch.tensor([0, 1, -1, 0], dtype=torch.long)
    enabled = torch.tensor([1, 1], dtype=torch.bool)

    def _check_projection(inputs, a, b, output, *, shared_a):
        reference = output.float().clone()
        wrapper.add_lora_fused_moe(
            output, inputs, a, b, expert_ids=eids, adapter_enabled=enabled, token_lora_mapping=mapping
        )
        for row, slot in enumerate(mapping.tolist()):
            if slot < 0:
                continue
            expert = eids[row].item()
            a_index, b_index = (0, expert) if shared_a else (expert, 0)
            for column, left, right in zip(reference[row].chunk(len(a)), a, b, strict=True):
                column += (inputs[row].float() @ left[slot, a_index].float().T) @ right[slot, b_index].float().T
        torch.testing.assert_close(output.float(), reference, atol=5e-2, rtol=5e-2)

    # w13 shares A, with two independent output slices. w2 shares B.
    w13_a = tuple(torch.randn(max_loras, 1, rank, hidden, dtype=torch.bfloat16) for _ in range(2))
    w13_b = tuple(torch.randn(max_loras, num_experts, inter, rank, dtype=torch.bfloat16) for _ in range(2))
    _check_projection(x, w13_a, w13_b, torch.randn(4, 2 * inter, dtype=torch.bfloat16), shared_a=True)

    x_w2 = torch.randn(4, inter, dtype=torch.bfloat16)
    w2_a = (torch.randn(max_loras, num_experts, rank, inter, dtype=torch.bfloat16),)
    w2_b = (torch.randn(max_loras, 1, hidden, rank, dtype=torch.bfloat16),)
    y_w2 = torch.randn(4, hidden, dtype=torch.bfloat16)
    _check_projection(x_w2, w2_a, w2_b, y_w2, shared_a=False)

    # Mismatched expert counts across slices fail fast instead of reading out of bounds.
    with pytest.raises(AssertionError, match="Unexpected MoE LoRA expert dimension"):
        wrapper.add_lora_fused_moe(
            y_w2,
            x_w2,
            (torch.ones(max_loras, 2, rank, inter, dtype=torch.bfloat16),),
            (torch.ones(max_loras, 4, hidden, rank, dtype=torch.bfloat16),),
            expert_ids=eids,
            adapter_enabled=enabled,
            token_lora_mapping=mapping,
        )


@pytest.mark.parametrize("layout", ["single", "packed", "sliced"])
@pytest.mark.parametrize(
    ("x_dtype", "inactive_val"),
    [(torch.bfloat16, 131072.0), (torch.float16, 40000.0)],
)
def test_lora_linear_matmul_suppresses_overflowing_inactive_rows(
    layout: str, x_dtype: torch.dtype, inactive_val: float
) -> None:
    wrapper = _make_wrapper()
    wrapper._single_lora_mask = torch.tensor([[1.0], [0.0], [1.0]], dtype=torch.float16)
    x = torch.tensor(
        [[1.0, -0.5, 0.25, 0.5], [inactive_val] * 4, [-0.5, 1.0, 0.5, -0.25]],
        dtype=x_dtype,
    )
    a0 = torch.full((1, 1, 2, 4), 2.0, dtype=torch.float16)
    a1 = torch.full((1, 1, 2, 4), -1.5, dtype=torch.float16)
    b0 = torch.full((1, 1, 3, 2), 0.5, dtype=torch.float16)
    b1 = torch.full((1, 1, 2, 2), 0.25, dtype=torch.float16)

    if layout == "single":
        y_base = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=x_dtype)
        y = y_base.clone()
        wrapper._lora_linear_matmul(y, x, (a0,), (b0,), 0.5, (3,), None, None, True)
        expected_delta = ((x.to(torch.float16) @ a0[0, 0].T) * 0.5) @ b0[0, 0].T
    else:
        y_base = torch.arange(15, dtype=x_dtype).reshape(3, 5) + 1.0
        y = y_base.clone()
        packed_a = torch.cat((a0, a1), dim=2) if layout == "packed" else None
        packed_b = None
        if layout == "packed":
            packed_b = torch.zeros(1, 1, 4, 5, dtype=torch.float16)
            packed_b[0, 0, :2, :3] = b0[0, 0].T
            packed_b[0, 0, 2:, 3:] = b1[0, 0].T
        wrapper._lora_linear_matmul(y, x, (a0, a1), (b0, b1), 0.5, (3, 2), packed_a, packed_b, True)
        d0 = ((x.to(torch.float16) @ a0[0, 0].T) * 0.5) @ b0[0, 0].T
        d1 = ((x.to(torch.float16) @ a1[0, 0].T) * 0.5) @ b1[0, 0].T
        expected_delta = torch.cat((d0, d1), dim=1)

    assert not torch.isnan(y).any() and not torch.isinf(y).any()
    torch.testing.assert_close(y[1], y_base[1], atol=0.0, rtol=0.0)
    for active_row in (0, 2):
        torch.testing.assert_close(y[active_row], y_base[active_row] + expected_delta[active_row].to(x_dtype))


@pytest.mark.parametrize("is_prefill", [False, True])
def test_expand_dtype_guard_overwrite_preserves_inactive_rows_and_neighbors(is_prefill: bool) -> None:
    wrapper = _mixed_batch_wrapper(is_prefill)
    wrapper.bgmv_expand = torch_ops.bgmv_expand
    wrapper.sgmv_expand = torch_ops.sgmv_expand
    wrapper.bgmv_expand_slice = torch_ops.bgmv_expand_slice
    wrapper.sgmv_expand_slice = torch_ops.sgmv_expand_slice

    torch.manual_seed(11)
    x = torch.randn(4, 3, dtype=torch.float32)
    w_b = torch.randn(2, 1, 4, 3, dtype=torch.bfloat16)
    y_sentinel = torch.full((4, 8), 3.5, dtype=torch.float32)
    y = y_sentinel.clone()
    wrapper._apply_expand(y, x, w_b, y_offset=2, y_slice_size=4, add_inputs=False)

    # Inactive row 2 and neighboring columns [0:2], [6:8] must keep exact sentinels.
    torch.testing.assert_close(y[:, :2], y_sentinel[:, :2], atol=0.0, rtol=0.0)
    torch.testing.assert_close(y[:, 6:], y_sentinel[:, 6:], atol=0.0, rtol=0.0)
    torch.testing.assert_close(y[2], y_sentinel[2], atol=0.0, rtol=0.0)
    for row, slot in ((0, 0), (1, 0), (3, 1)):
        ref = (x[row].bfloat16().float() @ w_b[slot, 0].float().T).bfloat16().float()
        torch.testing.assert_close(y[row, 2:6], ref, atol=2e-2, rtol=2e-2)

    y_emb = torch.full((4, 4), 2.25, dtype=torch.float32)
    wrapper.add_lora_embedding(y_emb, x, w_b, add_inputs=False)
    torch.testing.assert_close(y_emb[2], torch.full((4,), 2.25, dtype=torch.float32), atol=0.0, rtol=0.0)
