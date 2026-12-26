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
from vllm_ascend.lora import lora_ops, triton_ops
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
    ("device_type", "max_lora_rank", "backend"),
    [
        (AscendDeviceType._310P, 8, lora_ops),
        (AscendDeviceType.A2, 128, torch_ops),
        (AscendDeviceType.A2, 256, torch_ops),
        (AscendDeviceType.A2, 16, lora_ops),
        (AscendDeviceType.A3, 8, triton_ops),
        (AscendDeviceType.A3, 128, triton_ops),
        (AscendDeviceType.A3, 256, triton_ops),
        (AscendDeviceType.A5, 8, triton_ops),
    ],
)
@pytest.mark.parametrize(
    ("is_prefill", "capturing", "capture_safe_route", "native_route"),
    [
        (False, False, "decode", "decode"),
        (False, True, "decode", "decode"),
        (True, False, "prefill", "prefill"),
        (True, True, "decode", "prefill"),
    ],
)
def test_punica_init_selects_backend_and_capture_dispatch(
    device_type, max_lora_rank, backend, is_prefill, capturing, capture_safe_route, native_route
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
    assert wrapper.bgmv_shrink is backend.bgmv_shrink
    assert wrapper.bgmv_expand_slice is backend.bgmv_expand_slice
    assert wrapper.sgmv_shrink is backend.sgmv_shrink
    assert wrapper.sgmv_expand_slice is backend.sgmv_expand_slice
    wrapper.is_prefill = is_prefill
    expected_route = native_route if backend is lora_ops else capture_safe_route
    with (
        patch.object(wrapper, "_in_graph_mode", return_value=capturing),
        patch("vllm_ascend.lora.punica_npu._lora_is_capturing", return_value=capturing),
        patch.object(wrapper, "_shrink_prefill") as prefill,
        patch.object(wrapper, "_shrink_decode") as decode,
    ):
        wrapper._apply_shrink(torch.zeros(2, 8), torch.ones(2, 4), torch.ones(2, 8, 4), 1.0)
    routes = {"prefill": prefill, "decode": decode}
    routes[expected_route].assert_called_once()
    routes["decode" if expected_route == "prefill" else "prefill"].assert_not_called()


@pytest.mark.parametrize("device_type", [AscendDeviceType.A3, AscendDeviceType.A5])
def test_lora_without_native_schemas(device_type):
    with (
        patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=device_type),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
        patch.object(triton_ops, "HAS_TRITON", False),
    ):
        wrapper = PunicaWrapperNPU(4, 4, torch.device("cpu"))
        wrapper._sampler_indices[:3].copy_(torch.tensor([1, -1, 0]))
        x = torch.ones(3, 16, dtype=torch.bfloat16)
        a = torch.ones(2, 1, 8, 16, dtype=torch.bfloat16)
        b = torch.ones(2, 1, 2, 8, dtype=torch.bfloat16)
        b[1].mul_(2)
        # Keep the base logits in FP32, even for a padded vocabulary.
        logits = torch.full((3, 9), 0.0001)
        expected = logits.clone()
        expected[0, :2] += 128
        expected[2, :2] += 64
        wrapper.add_lora_logits(logits, x, a, b, 0.5)
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)

        # Keep the captured routing view while segments merge and rows retire.
        def host_copy(values, dtype, device, **kwargs):
            return torch.tensor(values, dtype=dtype, device=device)

        with patch("vllm.lora.punica_wrapper.utils.async_tensor_h2d", side_effect=host_copy):
            for route in ([0, 1, 0, 1], [1, 1, 1, 1], [0, -1], [0, 1, 1]):
                mapping = SimpleNamespace(
                    is_prefill=True, index_mapping=[s + 1 for s in route], prompt_mapping=[s + 1 for s in route]
                )
                wrapper.update_metadata(mapping, [1, 2], 2, 10)
                for compiling, capturing in ((False, False), (True, False), (False, True)):
                    with (
                        patch.object(torch.compiler, "is_compiling", return_value=compiling),
                        patch("vllm_ascend.lora.punica_npu._lora_is_capturing", return_value=capturing),
                    ):
                        assert wrapper._use_sgmv() == (not compiling and not capturing)
                        buf = torch.zeros(4, 8)
                        out = torch.full((4, 5), -7.0)
                        wrapper._apply_shrink(buf, torch.ones(4, 16), a, 0.5)
                        wrapper._apply_expand(out, buf, b, 1, 2, False)
                    expected = torch.full_like(out, -7.0)
                    for row, slot in enumerate(route):
                        if slot >= 0:
                            expected[row, 1:3] = 64 * (slot + 1)
                    torch.testing.assert_close(out, expected)
                    # Exercise the complete linear path, including the second
                    # slice and overwrite semantics when Triton is unavailable.
                    linear = torch.full((4, 4), -7.0)
                    wrapper.add_lora_linear(linear, torch.ones(4, 16), (a, a), (b, b), 0.5, (2, 2), add_inputs=False)
                    torch.testing.assert_close(linear, expected[:, 1:3].repeat(1, 2))
                    assert wrapper._sampler_indices[len(route) :].eq(-1).all()


@pytest.mark.parametrize("input_dtype,padding", [(torch.bfloat16, 0), (torch.float16, 3)])
def test_single_slot_linear_mixed_input_or_padding(input_dtype, padding):
    config = SimpleNamespace(max_lora_rank=8, max_loras=1, fully_sharded_loras=False, lora_dtype=torch.float16)
    with (
        patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch.object(lora_ops, "HAS_TRITON", True),
    ):
        wrapper = PunicaWrapperNPU(2, 2, torch.device("cpu"), lora_config=config)
        # A shorter decode reuses a padded graph with one retired slot.
        with patch("vllm.lora.punica_wrapper.utils.async_tensor_h2d", side_effect=torch.tensor):
            for route in ([1, 1], [1]):
                mapping = SimpleNamespace(is_prefill=False, index_mapping=route, prompt_mapping=route)
                wrapper.update_metadata(mapping, [1], 1, 10)
        assert wrapper._token_lora_indices.tolist() == [0, -1]
        assert wrapper._sampler_indices.tolist() == [0, -1]
        assert wrapper._single_lora_mask.flatten().tolist() == [1.0, 0.0]
        a = torch.ones(1, 1, 8, 16, dtype=torch.float16)
        b = torch.ones(1, 1, 8, 8, dtype=torch.float16)
        y = torch.full((2, 8 + padding), -1.0, dtype=torch.float16)
        expected = y.clone()
        expected[0, :8] += 64
        wrapper.add_lora_linear(y, torch.ones(2, 16, dtype=input_dtype), (a,), (b,), 0.5, (8,))
        torch.testing.assert_close(y, expected, atol=0, rtol=0)


def test_linear_warmup_skips_repeated_layer_shapes():
    seen: set[tuple] = set()
    x = torch.empty(16, 128, dtype=torch.bfloat16)
    y = x.new_empty(16, 256)
    expand, shrink = Mock(), Mock()
    expand.try_bgmv_linear.return_value = True

    def warm_layer():
        a = x.new_empty(2, 1, 8, 128)
        b = x.new_empty(2, 1, 256, 8)
        triton_ops.warmup_linear(seen, x, y, (a,), (b,), (256,), 1.0, True, 16)

    with (
        patch.object(triton_ops, "lora_expand", expand, create=True),
        patch.object(triton_ops, "lora_shrink", shrink, create=True),
    ):
        warm_layer()
        launches = (expand.try_bgmv_linear, shrink.try_lora_shrink, expand.try_lora_expand)
        counts = [op.call_count for op in launches]
        assert all(counts)
        warm_layer()
        assert [op.call_count for op in launches] == counts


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


@pytest.mark.parametrize("experts_a,experts_b", [(1, 2), (2, 1)])
def test_moe_lora_shared_factor_uses_adapter_slot(experts_a, experts_b):
    wrapper = _make_wrapper()
    wrapper.bgmv_shrink = triton_ops.bgmv_shrink
    wrapper.bgmv_expand_slice = triton_ops.bgmv_expand_slice
    # Distinct values for each flattened slot expose cross-adapter reads.
    a = torch.arange(1, 2 * experts_a + 1).float().view(2, experts_a, 1, 1).expand(-1, -1, 8, 16).contiguous()
    b = torch.arange(1, 2 * experts_b + 1).float().view(2, experts_b, 1, 1).expand(-1, -1, 2, 8).contiguous()
    y = torch.ones(5, 2)
    wrapper.add_lora_fused_moe(
        y,
        torch.ones(5, 16),
        (a,),
        (b,),
        expert_ids=torch.tensor([0, 1, 0, 1, 1]),
        adapter_enabled=torch.tensor([1, 1]),
        token_lora_mapping=torch.tensor([0, 0, 1, 1, -1]),
    )
    expected = 1 + 128 * torch.tensor([1.0, 2.0, 6.0, 8.0, 0.0])
    torch.testing.assert_close(y, expected[:, None].expand_as(y))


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
def test_cross_dtype_math_and_overwrite_preserves_inactive_and_neighbors(is_prefill: bool) -> None:
    bf, f16, f32, i32 = torch.bfloat16, torch.float16, torch.float32, torch.int32
    for act_dt, w_dt in ((f32, bf), (f16, bf), (bf, f16)):
        wg, seen = _make_wrapper(is_prefill=is_prefill), list[tuple[torch.dtype, torch.dtype]]()

        def _rec(is_sh: bool, inp, wt, out, _s=seen) -> None:
            assert (inp.dtype, out.dtype) == ((wt.dtype, f32) if is_sh else (f32, wt.dtype))
            _s.append((inp.dtype if is_sh else out.dtype, wt.dtype))
            out.fill_(2.0) if is_sh else out.add_(1.5)

        sh = lambda i, wt, o, *a, _r=_rec, **k: _r(True, i, wt, o)
        ex = lambda i, wt, o, *a, _r=_rec, **k: _r(False, i, wt, o)
        ex_s = lambda i, wt, o, *a, _r=_rec, **k: _r(False, i, wt, o[:, a[-3] : a[-3] + a[-2]])
        for p in ("sgmv", "bgmv"):
            wg.__dict__.update({f"{p}_shrink": sh, f"{p}_expand": ex, f"{p}_expand_slice": ex_s})
        b0, x0 = torch.zeros(2, 4), torch.ones(2, 8, dtype=act_dt)
        wa0, wb0 = torch.ones(2, 4, 8, dtype=w_dt), torch.ones(2, 8, 4, dtype=w_dt)
        wg._apply_shrink(b0, x0, wa0, 0.5)
        for add_in in (True, False):
            ye, ee = torch.full((2, 6), 2.0, dtype=act_dt), torch.full((2, 6), 2.0, dtype=act_dt)
            wg._apply_expand(ye, b0, torch.ones(2, 4, 4, dtype=w_dt), 1, 4, add_inputs=add_in)
            ee[:, 1:5] = 3.5 if add_in else 1.5
            assert ye.dtype == act_dt and torch.allclose(ye, ee)
        for fn, args in (
            (wg.add_lora_embedding, (torch.ones(2, 4, dtype=act_dt), wb0)),
            (wg.add_lora_logits, (x0, wa0, wb0, 0.5)),
        ):
            oy = torch.ones(2, 8, dtype=act_dt)
            fn(oy, *args)
            torch.testing.assert_close(oy, torch.full((2, 8), 2.5, dtype=act_dt))
        assert seen == [(w_dt, w_dt)] * 6

    w = _make_wrapper(is_prefill=is_prefill)
    w.batch_size, w.max_length, w.token_nums, w.indices_len = 3, 2, 4, [4, 4, 3, 3]
    w._single_lora_slot, w._single_lora_mask, w._max_num_batched_tokens = False, None, 8
    w._lora_shrink_buffers, w._lora_triton_workspaces = {}, {}
    w._seq_start_locs = torch.tensor([0, 2, 3, 4], dtype=i32)
    w._seq_lengths = torch.tensor([2, 1, 1], dtype=i32)
    w._lora_indices_per_batch = torch.tensor([0, -1, 1], dtype=i32)
    w._token_lora_indices = torch.tensor([0, 0, -1, 1], dtype=torch.int64)
    for p in ("bgmv", "sgmv"):
        for op in ("shrink", "expand", "expand_slice"):
            setattr(w, f"{p}_{op}", getattr(torch_ops, f"{p}_{op}"))
    torch.manual_seed(42)
    x, a, b = torch.randn(4, 8, dtype=bf), torch.randn(2, 1, 4, 8, dtype=bf), torch.randn(2, 1, 6, 4, dtype=bf)
    y_base = torch.randn(4, 6)
    y, y_ref = y_base.clone(), y_base.clone()
    w._lora_linear_kernel(y, x, (a,), (b,), 0.5, (6,))
    for row, slot in enumerate(w._token_lora_indices.tolist()):
        if slot >= 0:
            y_ref[row] += (((x[row].float() @ a[slot, 0].float().T) * 0.5) @ b[slot, 0].float().T).to(bf).float()
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=2e-2)

    xe, wb, y_sent = torch.randn(4, 3), torch.randn(2, 1, 4, 3, dtype=bf), torch.full((4, 8), 3.5)
    y_ov = y_sent.clone()
    w._apply_expand(y_ov, xe, wb, y_offset=2, y_slice_size=4, add_inputs=False)
    for sl in ((slice(None), slice(None, 2)), (slice(None), slice(6, None)), (2, slice(None))):
        torch.testing.assert_close(y_ov[sl], y_sent[sl], atol=0.0, rtol=0.0)
    for row, slot in ((0, 0), (1, 0), (3, 1)):
        torch.testing.assert_close(
            y_ov[row, 2:6], (xe[row].to(bf).float() @ wb[slot, 0].float().T).to(bf).float(), atol=2e-2, rtol=2e-2
        )
    y_emb = torch.full((4, 4), 2.25)
    w.add_lora_embedding(y_emb, xe, wb, add_inputs=False)
    torch.testing.assert_close(y_emb[2], torch.full((4,), 2.25), atol=0.0, rtol=0.0)


def test_add_lora_fused_moe_shared_loras_bounds_and_triton_mixed_dtype() -> None:
    from vllm.lora.layers import LoRAMapping

    w, bf, f16 = _make_wrapper(), torch.bfloat16, torch.float16
    w.bgmv_shrink, w.bgmv_expand_slice = torch_ops.bgmv_shrink, torch_ops.bgmv_expand_slice
    torch.manual_seed(7)
    eids, mp, en = torch.tensor([0, 2, 3, 1]), torch.tensor([0, 1, -1, 0]), torch.tensor([1, 1], dtype=torch.bool)
    x, y = torch.randn(4, 6, dtype=f16), torch.randn(4, 10, dtype=f16)
    la = tuple(torch.randn(2, 1, 3, 6, dtype=bf) for _ in range(2))
    lb = tuple(torch.randn(2, 4, 5, 3, dtype=bf) for _ in range(2))
    ref = y.float().clone()
    w.add_lora_fused_moe(y, x, la, lb, expert_ids=eids, adapter_enabled=en, token_lora_mapping=mp)
    for row, slot in enumerate(mp.tolist()):
        if slot >= 0:
            for col, a, b in zip(ref[row].chunk(2), la, lb, strict=True):
                col += (x[row].to(bf).float() @ a[slot, 0].float().T) @ b[slot, eids[row]].float().T
    assert y.dtype == f16
    torch.testing.assert_close(y.float(), ref, atol=5e-2, rtol=5e-2)
    b1, b2 = (torch.ones(2, 2, 3, 6, dtype=bf),), (torch.ones(2, 4, 6, 3, dtype=bf),)
    with pytest.raises(AssertionError, match="Unexpected MoE LoRA expert dimension"):
        w.add_lora_fused_moe(y[:, :6], x, b1, b2, expert_ids=eids, adapter_enabled=en, token_lora_mapping=mp)
    from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

    PunicaWrapperBase.__init__(w, 8, 4, torch.device("cpu"))
    w._single_lora_mask, w.bgmv_shrink, w.bgmv_expand_slice = None, Mock(), Mock()
    w.update_metadata(LoRAMapping((0, 7, 0), (0, 7, 0), is_prefill=False), [7, 11], 2, 100)
    assert w.active_lora_slots == {0} and not w.no_lora
    # Zero-logit chunked-prefill chunks have prompt_mapping=() while index_mapping carries active LoRA IDs.
    w.update_metadata(LoRAMapping((11, 11, 11, 11), (), is_prefill=True), [7, 11], 2, 100)
    assert w.active_lora_slots == {1} and not w.no_lora
    # Inactive slots short-circuit without scanning token mappings; base-only batches clear active_lora_slots.
    w.update_metadata(LoRAMapping((0, 0, -1), (), is_prefill=True), [None, None], 2, 100)
    assert w.active_lora_slots == set() and w.no_lora
    w.update_metadata(LoRAMapping((0, -1, 0), (0,), is_prefill=False), [7, 11], 2, 100)
    assert w.active_lora_slots == set() and w.no_lora
    o24, e_bad, m_bad = (torch.ones(2, 4, 1, 1),), torch.tensor([4, -1, 3, 0]), torch.tensor([0, 1, 1, 2])
    w.add_lora_fused_moe(
        torch.zeros(4, 1), torch.ones(4, 1), o24, o24, expert_ids=e_bad, token_lora_mapping=m_bad, adapter_enabled=en
    )
    assert w.bgmv_shrink.call_args.args[3].tolist() == [-1, -1, 7, -1]

    wt = _make_wrapper(is_prefill=False, device_type=AscendDeviceType.A3)
    wt._use_triton_lora = True
    wt.bgmv_shrink, wt.bgmv_expand = triton_ops.bgmv_shrink, triton_ops.bgmv_expand
    wt.bgmv_expand_slice = triton_ops.bgmv_expand_slice
    wt._token_lora_indices = wt._sampler_indices = torch.tensor([0, -1], dtype=torch.int64)
    xt = torch.tensor([[131072.0], [131072.0]], dtype=bf)
    at, bt = torch.full((1, 1, 1, 1), 2.0**-12, dtype=f16), torch.ones((1, 1, 1, 1), dtype=f16)
    buf, yl, ym = (torch.zeros((2, 1)) for _ in range(3))
    wt._apply_shrink(buf, xt, at, 1.0)
    wt.add_lora_logits(yl, xt, at, bt, 1.0)
    e0, a1, m0 = torch.tensor([0, 0]), torch.tensor([1], dtype=torch.bool), torch.tensor([0, -1])
    wt.add_lora_fused_moe(ym, xt, (at,), (bt,), expert_ids=e0, adapter_enabled=a1, token_lora_mapping=m0)
    for out in (buf, yl, ym):
        torch.testing.assert_close(out, torch.tensor([[32.0], [0.0]]), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("layout", ["single", "packed", "sliced"])
@pytest.mark.parametrize(("x_dtype", "inactive_val"), [(torch.bfloat16, 131072.0), (torch.float16, 40000.0)])
def test_lora_linear_matmul_suppresses_overflowing_inactive_rows(
    layout: str, x_dtype: torch.dtype, inactive_val: float
) -> None:
    w, fp16 = _make_wrapper(), torch.float16
    w._single_lora_mask = torch.tensor([[1.0], [0.0], [1.0]], dtype=fp16)
    x = torch.tensor([[1.0, -0.5, 0.25, 0.5], [inactive_val] * 4, [-0.5, 1.0, 0.5, -0.25]], dtype=x_dtype)
    a0, a1 = torch.full((1, 1, 2, 4), 2.0, dtype=fp16), torch.full((1, 1, 2, 4), -1.5, dtype=fp16)
    b0, b1 = torch.full((1, 1, 3, 2), 0.5, dtype=fp16), torch.full((1, 1, 2, 2), 0.25, dtype=fp16)
    d0 = ((x.to(fp16) @ a0[0, 0].T) * 0.5) @ b0[0, 0].T
    if layout == "single":
        y_base = torch.arange(1, 10, dtype=x_dtype).reshape(3, 3)
        sl: tuple[int, ...] = (3,)
        la: tuple[torch.Tensor, ...] = (a0,)
        lb: tuple[torch.Tensor, ...] = (b0,)
        pa, pb, exp = None, None, d0
    else:
        y_base, sl, la, lb = torch.arange(1, 16, dtype=x_dtype).reshape(3, 5), (3, 2), (a0, a1), (b0, b1)
        pa = torch.cat((a0, a1), dim=2) if layout == "packed" else None
        pb = torch.zeros(1, 1, 4, 5, dtype=fp16) if layout == "packed" else None
        if pb is not None:
            pb[0, 0, :2, :3], pb[0, 0, 2:, 3:] = b0[0, 0].T, b1[0, 0].T
        exp = torch.cat((d0, ((x.to(fp16) @ a1[0, 0].T) * 0.5) @ b1[0, 0].T), dim=1)
    y = y_base.clone()
    w._lora_linear_matmul(y, x, la, lb, 0.5, sl, pa, pb, True)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y[1], y_base[1], atol=0.0, rtol=0.0)
    for row in (0, 2):
        torch.testing.assert_close(y[row], y_base[row] + exp[row].to(x_dtype))
    if layout == "single" and x_dtype is torch.float16:
        # Active row with FP16 weights into FP32 target must stay in FP32 to avoid intermediate overflow.
        w._single_lora_mask = torch.tensor([[1.0]], dtype=fp16)
        y_f32 = torch.zeros(1, 32, dtype=torch.float32)
        w._lora_linear_matmul(
            y_f32,
            torch.full((1, 4096), 0.5, dtype=fp16),
            (torch.ones(1, 1, 64, 4096, dtype=fp16),),
            (torch.ones(1, 1, 32, 64, dtype=fp16),),
            1.0,
            (32,),
            None,
            None,
            True,
        )
        torch.testing.assert_close(y_f32, torch.full((1, 32), 131072.0, dtype=torch.float32))


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType._310P])
@pytest.mark.parametrize("is_prefill", [True, False])
def test_csrc_multi_slot_narrow_projection_and_overwrite_fallback(
    device_type: AscendDeviceType, is_prefill: bool
) -> None:
    from vllm.lora.layers import LoRAMapping

    dt = torch.float16 if device_type is AscendDeviceType._310P else torch.bfloat16
    cfg = SimpleNamespace(max_lora_rank=64, max_loras=2, fully_sharded_loras=False, lora_dtype=dt)
    calls = {"shrink": 0, "expand": 0}

    def _row_slots(indices: torch.Tensor, seq_lens: torch.Tensor | None, rows: int) -> list[int]:
        if seq_lens is None:
            return indices[:rows].tolist()
        out: list[int] = []
        for slot, count in zip(indices.tolist(), seq_lens.tolist(), strict=False):
            out.extend([int(slot)] * int(count))
        return (out + [-1] * rows)[:rows]

    def _csrc_shrink(x, weight, indices, *rest) -> None:
        seq_lens, y, scale = (rest[0], rest[1], rest[2]) if len(rest) == 3 else (None, rest[0], rest[1])
        assert x.ndim == y.ndim == 2 and x.size(0) > 0 and y.size(0) > 0
        assert x.is_contiguous() and weight.is_contiguous() and y.is_contiguous()
        assert x.dtype == weight.dtype == dt and y.dtype == torch.float32
        assert x.size(1) > y.size(1) > 0 and weight.shape[-2:] == (y.size(1), x.size(1))
        assert (x.size(1) * x.element_size()) % 32 == 0 and (y.size(1) * y.element_size()) % 32 == 0
        calls["shrink"] += 1
        w = weight[:, 0] if weight.ndim == 4 else weight
        for row, slot in enumerate(_row_slots(indices, seq_lens, x.size(0))):
            if slot >= 0:
                y[row].copy_((x[row].float() @ w[slot].float().T) * float(scale))

    def _csrc_expand(x, weight, indices, *rest) -> None:
        seq_lens, y, off, sl = (
            (rest[0], rest[1], rest[2], rest[3]) if len(rest) == 4 else (None, rest[0], rest[1], rest[2])
        )
        assert x.ndim == y.ndim == 2 and x.size(0) > 0 and y.size(0) > 0
        assert x.is_contiguous() and weight.is_contiguous() and y.is_contiguous()
        assert x.dtype == torch.float32 and y.dtype == weight.dtype == dt
        r, full_d, es = x.size(1), y.size(1), y.element_size()
        assert r in (8, 16, 32, 64) and r <= sl and 0 <= off <= full_d - sl and weight.shape[-2:] == (sl, r)
        assert (sl * es) % 32 == 0 and (full_d * es) % 32 == 0 and (off * es) % 32 == 0 and ((sl % 4096) * r) % 64 == 0
        calls["expand"] += 1
        w = weight[:, 0] if weight.ndim == 4 else weight
        for row, slot in enumerate(_row_slots(indices, seq_lens, x.size(0))):
            if slot >= 0:
                y[row, off : off + sl].add_((x[row] @ w[slot].float().T).to(dt))

    csrc_strict = SimpleNamespace(
        bgmv_shrink=Mock(side_effect=_csrc_shrink),
        sgmv_shrink=Mock(side_effect=_csrc_shrink),
        bgmv_expand=Mock(side_effect=_csrc_expand),
        sgmv_expand=Mock(side_effect=_csrc_expand),
    )
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile", return_value=get_hardware_profile(device_type)
        ),
        patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=device_type),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch(
            "vllm.lora.punica_wrapper.utils.async_tensor_h2d",
            side_effect=lambda v, dtype, device, **_: torch.tensor(v, dtype=dtype, device=device),
        ),
        patch.object(torch.ops, "_C_ascend", csrc_strict, create=True),
    ):
        w = PunicaWrapperNPU(8, 4, torch.device("cpu"), lora_config=cfg)
        assert w._use_csrc_lora_ops and w._single_lora_mask is None
        mapping = LoRAMapping((1, 0, 2, 1), (1, 0, 2, 1), is_prefill=is_prefill)
        w.update_metadata(mapping, [1, 2], 2, 100)
        w._sampler_indices[:4].copy_(torch.tensor([0, -1, 1, 0]))
        torch.manual_seed(19)
        # Cover: rank>slice (64>32, in=48<=64), 48B unaligned out_dim=24 (rank=8<=24),
        # repeat-truncating out_dim=12 ((12*8)%64!=0), unaligned in_dim=24 (24>8), and unaligned y_offset=(24, 32).
        for in_d, r, slices in ((48, 64, (32,)), (32, 8, (24,)), (32, 8, (12,)), (24, 8, (32,)), (32, 8, (24, 32))):
            x = torch.randn(4, in_d, dtype=dt)
            la = tuple(torch.randn(2, 1, r, in_d, dtype=dt) for _ in slices)
            lb = tuple(torch.randn(2, 1, s, r, dtype=dt) for s in slices)
            out_d = sum(slices)
            y_base = torch.randn(4, out_d, dtype=dt)
            y_add, y_ov = y_base.clone(), y_base.clone()
            prev_expand = calls["expand"]
            w.add_lora_linear(y_add, x, la, lb, 0.5, slices, add_inputs=True)
            if slices in ((24,), (12,), (24, 32)) or r > slices[0]:
                assert calls["expand"] == prev_expand
            w.add_lora_linear(y_ov, x, la, lb, 0.5, slices, add_inputs=False)
            for row, slot in ((0, 0), (1, -1), (2, 1), (3, 0)):
                if slot < 0:
                    torch.testing.assert_close(y_add[row], y_base[row], atol=0.0, rtol=0.0)
                    torch.testing.assert_close(y_ov[row], y_base[row], atol=0.0, rtol=0.0)
                else:
                    deltas = [
                        (((x[row].float() @ a[slot, 0].float().T) * 0.5) @ b[slot, 0].float().T).to(dt)
                        for a, b in zip(la, lb, strict=True)
                    ]
                    delta = torch.cat(deltas, dim=-1)
                    torch.testing.assert_close(y_add[row], y_base[row] + delta, atol=3e-2, rtol=3e-2)
                    torch.testing.assert_close(y_ov[row], delta, atol=3e-2, rtol=3e-2)
        # Unaligned full_dim (40) with aligned slice (32), embedding/moe/logits narrow & unaligned shapes.
        x_emb, prev = torch.randn(4, 8, dtype=dt), dict(calls)
        w.add_lora_embedding(torch.zeros(4, 24, dtype=dt), x_emb, torch.randn(2, 1, 24, 8, dtype=dt))
        w._apply_expand(torch.zeros(4, 40, dtype=dt), x_emb, torch.randn(2, 1, 32, 8, dtype=dt), 0, 32, True)
        xm, ym = torch.randn(4, 24, dtype=dt), torch.zeros(4, 24, dtype=dt)
        am, bm = (torch.randn(2, 2, 8, 24, dtype=dt),), (torch.randn(2, 2, 24, 8, dtype=dt),)
        e_m, en_m, mp_m = torch.tensor([0, 1, 1, 0]), torch.tensor([1, 1]), torch.tensor([0, -1, 1, 0])
        w.add_lora_fused_moe(ym, xm, am, bm, expert_ids=e_m, adapter_enabled=en_m, token_lora_mapping=mp_m)
        torch.testing.assert_close(ym[1], torch.zeros(24, dtype=dt), atol=0.0, rtol=0.0)
        for out_l in (24, 12):
            xl, yl = torch.randn(4, 24, dtype=dt), torch.zeros(4, out_l, dtype=dt)
            al, bl = torch.randn(2, 1, 8, 24, dtype=dt), torch.randn(2, 1, out_l, 8, dtype=dt)
            w.add_lora_logits(yl, xl, al, bl, 0.5)
            torch.testing.assert_close(yl[1], torch.zeros(out_l, dtype=dt), atol=0.0, rtol=0.0)
            exp0 = (((xl[0].float() @ al[0, 0].float().T) * 0.5) @ bl[0, 0].float().T).to(dt)
            torch.testing.assert_close(yl[0], exp0, atol=3e-2, rtol=3e-2)
        assert calls == prev
        # Regression: FP32 fallback targets must not pre-cast to FP16 and overflow to inf, and zero-row
        # inputs must bypass C++ kernels (avoiding zero num_tokens_per_core division).
        fp16 = torch.float16
        yl_ov1, yl_ov2 = torch.zeros(1, 12, dtype=torch.float32), torch.zeros(1, 12, dtype=torch.float32)
        w.add_lora_logits(
            yl_ov1,
            torch.full((1, 8), 1024.0, dtype=fp16),
            torch.ones(1, 1, 8, 8, dtype=fp16),
            torch.full((1, 1, 12, 8), 2.0, dtype=fp16),
            1.0,
        )
        w.add_lora_logits(
            yl_ov2,
            torch.full((1, 8), 131072.0, dtype=torch.bfloat16),
            torch.full((1, 1, 8, 8), 2.0**-12, dtype=fp16),
            torch.ones(1, 1, 12, 8, dtype=fp16),
            1.0,
        )
        torch.testing.assert_close(yl_ov1, torch.full((1, 12), 131072.0, dtype=torch.float32))
        torch.testing.assert_close(yl_ov2, torch.full((1, 12), 2048.0, dtype=torch.float32))
        # Aligned out_dim=16/64 & hidden_in>rank BF16->FP16 with FP32 target must also bypass FP16 temp delta/cast.
        yl_ov16, yl_ov16_gt = torch.zeros(1, 16, dtype=torch.float32), torch.zeros(1, 16, dtype=torch.float32)
        w.add_lora_logits(
            yl_ov16,
            torch.full((1, 8), 1024.0, dtype=fp16),
            torch.ones(1, 1, 8, 8, dtype=fp16),
            torch.full((1, 1, 16, 8), 2.0, dtype=fp16),
            1.0,
        )
        w.add_lora_logits(
            yl_ov16_gt,
            torch.full((1, 16), 131072.0, dtype=torch.bfloat16),
            torch.full((1, 1, 8, 16), 2.0**-12, dtype=fp16),
            torch.ones(1, 1, 16, 8, dtype=fp16),
            1.0,
        )
        torch.testing.assert_close(yl_ov16, torch.full((1, 16), 131072.0, dtype=torch.float32))
        torch.testing.assert_close(yl_ov16_gt, torch.full((1, 16), 4096.0, dtype=torch.float32))
        for moe_out in (32, 64):
            ym_ov = torch.zeros(1, moe_out, dtype=torch.float32)
            w.add_lora_fused_moe(
                ym_ov,
                torch.full((1, 64), 32.0, dtype=fp16),
                (torch.ones(1, 1, 64, 64, dtype=fp16),),
                (torch.ones(1, 1, moe_out, 64, dtype=fp16),),
                expert_ids=torch.tensor([0]),
                adapter_enabled=torch.tensor([1]),
                token_lora_mapping=torch.tensor([0]),
            )
            torch.testing.assert_close(ym_ov, torch.full((1, moe_out), 131072.0, dtype=torch.float32))
        w.add_lora_logits(
            torch.empty(0, 16, dtype=dt),
            torch.empty(0, 8, dtype=dt),
            torch.ones(1, 1, 8, 8, dtype=dt),
            torch.ones(1, 1, 16, 8, dtype=dt),
            1.0,
        )
        w.add_lora_linear(
            torch.empty(0, 32, dtype=dt),
            torch.empty(0, 32, dtype=dt),
            (torch.ones(1, 1, 8, 32, dtype=dt),),
            (torch.ones(1, 1, 32, 8, dtype=dt),),
            1.0,
            (32,),
        )
        assert calls == prev
        a32, b32 = (torch.ones(2, 1, 8, 32, dtype=dt),), (torch.ones(2, 1, 32, 8, dtype=dt),)
        w.add_lora_linear(torch.zeros(4, 32, dtype=dt), torch.ones(32, 4, dtype=dt).T, a32, b32, 1.0, (32,))
        assert calls == {"shrink": prev["shrink"], "expand": prev["expand"] + 1}
        w.add_lora_linear(torch.zeros(4, 32, dtype=dt), torch.ones(4, 32, dtype=dt), a32, b32, 1.0, (32,))
        assert calls == {"shrink": prev["shrink"] + 1, "expand": prev["expand"] + 2}
