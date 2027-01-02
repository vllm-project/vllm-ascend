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
    wrapper._force_lora_bmm_expand_slice = False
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
    assert wrapper._single_lora_slot is True
    assert wrapper._single_lora_mask is not None


def test_custom_ops_expand_narrow_tp_slice_with_mixed_slots() -> None:
    wrapper = _make_wrapper(is_prefill=True)
    wrapper._token_lora_indices = torch.tensor([1, -1, 0, 1])
    weights = torch.ones(2, 1, 16, 32, dtype=torch.float16)
    weights[1].mul_(2)
    y = torch.ones(4, 48, dtype=torch.float16)
    wrapper._apply_expand(y, torch.ones(4, 32), weights, 16, 16)
    expected = torch.ones_like(y)
    expected[:, 16:32] += torch.tensor([64, 0, 32, 64], dtype=y.dtype)[:, None]
    torch.testing.assert_close(y, expected)


def test_narrow_expand_skips_prefill_without_lora() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=True)
    wrapper._token_lora_indices.fill_(-1)
    y = torch.ones(4, 16)
    wrapper._apply_expand(y, torch.ones(4, 32), torch.ones(2, 16, 32), 0, 16, add_inputs=False)
    torch.testing.assert_close(y, torch.ones_like(y))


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


def test_bmm_expand_slice_fallback():
    """rank > slice width routes to the matmul fallback and stays correct."""
    wrapper = _make_wrapper()
    wrapper._force_lora_bmm_expand_slice = True

    wrapper._token_lora_indices = torch.zeros(8, dtype=torch.int64)

    T, R, SLICE, Y = 8, 32, 24, 64
    torch.manual_seed(0)
    x = torch.randn(T, R, dtype=torch.bfloat16)
    w = torch.randn(2, 1, SLICE, R, dtype=torch.bfloat16)
    y = torch.randn(T, Y, dtype=torch.bfloat16)
    y_ref = y.clone()

    wrapper._bmm_expand_slice(y, x, w, 16, SLICE, add_inputs=True)

    delta = (x.to(torch.float32).unsqueeze(1) * w[0, 0].to(torch.float32)).sum(-1)
    y_ref[:, 16 : 16 + SLICE] += delta.to(torch.bfloat16)
    diff = (y[:, 16 : 16 + SLICE].float() - y_ref[:, 16 : 16 + SLICE].float()).abs().max()
    assert diff < 0.5

    # inactive tokens (index -1) must not be written
    wrapper._token_lora_indices = torch.tensor([0, 0, 0, -1, 0, 0, 0, 0])
    y2 = torch.zeros(T, Y, dtype=torch.bfloat16)
    wrapper._bmm_expand_slice(y2, x, w, 16, SLICE, add_inputs=True)
    assert (y2[3] == 0).all()

    # the guard is static shape arithmetic: forced, then unforced
    assert wrapper._requires_bmm_expand_slice(torch.empty(1, 32), 24) is True
    wrapper._force_lora_bmm_expand_slice = False
    assert wrapper._requires_bmm_expand_slice(torch.empty(1, 16), 24) is False
    # rank == slice width is the boundary the fused kernel accepts (9B TP1)
    assert wrapper._requires_bmm_expand_slice(torch.empty(1, 32), 32) is False
    wrapper._force_lora_bmm_expand_slice = True
    assert wrapper._requires_bmm_expand_slice(torch.empty(1, 16), 24) is True


def test_bmm_expand_slice_empty_rows_is_noop():
    wrapper = _make_wrapper()
    wrapper._token_lora_indices = torch.zeros(0, dtype=torch.int64)
    x = torch.empty(0, 32, dtype=torch.bfloat16)
    w = torch.randn(2, 1, 24, 32, dtype=torch.bfloat16)
    y = torch.randn(0, 64, dtype=torch.bfloat16)
    wrapper._bmm_expand_slice(y, x, w, 16, 24, add_inputs=True)
    assert y.shape == (0, 64)


def test_bmm_expand_slice_multi_adapter_selects_per_token_weights():
    wrapper = _make_wrapper()
    T, R, SLICE, Y = 8, 32, 24, 64
    wrapper._token_lora_indices = torch.tensor([0, 1, 0, 1, -1, 1, 0, 1])
    torch.manual_seed(1)
    x = torch.randn(T, R, dtype=torch.bfloat16)
    w = torch.randn(2, 1, SLICE, R, dtype=torch.bfloat16)
    y = torch.zeros(T, Y, dtype=torch.bfloat16)

    wrapper._bmm_expand_slice(y, x, w, 16, SLICE, add_inputs=True)

    xf = x.to(torch.float32)
    for row, idx in enumerate(wrapper._token_lora_indices.tolist()):
        if idx < 0:
            assert (y[row] == 0).all()
            continue
        delta = xf[row] @ w[idx, 0].to(torch.float32).t()
        torch.testing.assert_close(y[row, 16 : 16 + SLICE], delta.to(torch.bfloat16), rtol=2e-2, atol=2e-2)
        assert (y[row, :16] == 0).all() and (y[row, 16 + SLICE :] == 0).all()


def test_bmm_expand_slice_rejects_inconsistent_shapes():
    from vllm_ascend.lora.punica_npu import _lora_bmm_expand_slice_op

    x = torch.randn(4, 32, dtype=torch.bfloat16)
    w = torch.randn(2, 1, 24, 32, dtype=torch.bfloat16)
    y = torch.zeros(4, 64, dtype=torch.bfloat16)
    indices = torch.zeros(4, dtype=torch.int64)

    with pytest.raises(AssertionError, match="indices has 3 rows"):
        _lora_bmm_expand_slice_op(y, x, w, indices[:3], 16, 24, True)

    with pytest.raises(AssertionError, match="does not match weight rank"):
        _lora_bmm_expand_slice_op(y, torch.randn(4, 16, dtype=torch.bfloat16), w, indices, 16, 24, True)

    with pytest.raises(AssertionError, match="single-layer weight view"):
        _lora_bmm_expand_slice_op(y, x, torch.randn(2, 3, 24, 32, dtype=torch.bfloat16), indices, 16, 24, True)

    with pytest.raises(AssertionError, match="y has 2 rows"):
        _lora_bmm_expand_slice_op(torch.zeros(2, 64, dtype=torch.bfloat16), x, w, indices, 16, 24, True)


def test_lora_linear_multi_lora_bad_shape_routes_to_kernel_guarded_fallback() -> None:
    # max_loras > 1: no single-adapter mask exists, but rank > slice width
    # must still avoid the fused expand kernels (they TORCH_CHECK and crash).
    wrapper = _make_wrapper()
    wrapper._single_lora_slot = False
    wrapper._single_lora_mask = None
    wrapper._force_lora_bmm_expand_slice = False
    wrapper._lora_linear_kernel = Mock()
    wrapper._lora_linear_matmul = Mock()
    wrapper._wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wrapper._wrapper_id] = wrapper

    y = torch.zeros(2, 32, dtype=torch.bfloat16)
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    a = [torch.zeros(2, 1, 32, 8, dtype=torch.bfloat16) for _ in range(2)]
    b = [torch.zeros(2, 1, 16, 32, dtype=torch.bfloat16) for _ in range(2)]

    lora_ops.lora_linear(wrapper._wrapper_id, y, x, a, b, 1.0, [16, 16], None, None, True)

    wrapper._lora_linear_kernel.assert_called_once()
    wrapper._lora_linear_matmul.assert_not_called()

    # the kernel path then dispatches per slice through the guarded fallback:
    # x here is the shrink buffer [tokens, rank=32], wider than the 16 slice
    wrapper._token_lora_indices = torch.zeros(2, dtype=torch.int64)
    wrapper._bmm_expand_slice = Mock()
    shrink = torch.zeros(2, 32, dtype=torch.bfloat16)
    wrapper._apply_expand(y, shrink, b[0], 0, 16, True)
    wrapper._bmm_expand_slice.assert_called_once()
    wrapper.bgmv_expand_slice.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()


# ---------------------------------------------------------------------------
# Contract matrix: the matmul fallback must match the fused expand kernels for
# every combination of adapter indices (incl. -1), add_inputs, and destination
# initial values. The fused kernels `continue` on a negative index before any
# destination write (csrc/kernels/bgmv_expand.cpp, csrc/kernels/sgmv_expand.cpp),
# so inactive rows must stay bit-identical even on the overwrite path. A
# regression here once cleared pre-existing outputs via masked_fill_ + copy_.
# ---------------------------------------------------------------------------

_INDEX_PATTERNS = {
    "all_active": [0, 1, 0, 1, 1, 0],
    "mixed": [0, -1, 1, -1, 0, 1],
    "all_inactive": [-1, -1, -1, -1, -1, -1],
    "single_active": [-1, -1, 1, -1, -1, -1],
}


def _expand_slice_fp32_reference(y, x, w, indices, y_offset, slice_size, add_inputs):
    """Per-row reference: only active rows are written, in fp32, cast once."""
    ref = y.clone()
    for row, idx in enumerate(indices.tolist()):
        if idx < 0:
            continue
        delta = x[row].to(torch.float32) @ w[idx, 0].to(torch.float32).t()
        target = ref[row, y_offset : y_offset + slice_size]
        if add_inputs:
            target += delta.to(y.dtype)
        else:
            target.copy_(delta.to(y.dtype))
    return ref


@pytest.mark.parametrize("pattern", list(_INDEX_PATTERNS))
@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("y_init", ["zeros", "random"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape_case", ["rank_gt_slice", "rank_eq_slice"])
def test_bmm_expand_slice_semantics_matrix(pattern, add_inputs, y_init, dtype, shape_case):
    from vllm_ascend.lora.punica_npu import _lora_bmm_expand_slice_op

    indices_list = _INDEX_PATTERNS[pattern]
    rows = len(indices_list)
    rank = 32
    slice_size = 24 if shape_case == "rank_gt_slice" else 32
    y_offset, y_width = 16, 64
    torch.manual_seed(7)
    x = torch.randn(rows, rank, dtype=dtype)
    w = torch.randn(2, 1, slice_size, rank, dtype=dtype)
    y = torch.zeros(rows, y_width, dtype=dtype) if y_init == "zeros" else torch.randn(rows, y_width, dtype=dtype)
    y_before = y.clone()
    indices = torch.tensor(indices_list, dtype=torch.int64)

    _lora_bmm_expand_slice_op(y, x, w, indices, y_offset, slice_size, add_inputs)

    inactive = indices < 0
    active = ~inactive
    # Inactive rows and everything outside the slice: bit-identical, always.
    assert torch.equal(y[inactive], y_before[inactive])
    outside = torch.ones(y_width, dtype=torch.bool)
    outside[y_offset : y_offset + slice_size] = False
    assert torch.equal(y[:, outside], y_before[:, outside])
    # Active rows: match the fp32 per-row reference within one rounding step.
    if active.any():
        ref = _expand_slice_fp32_reference(y_before, x, w, indices, y_offset, slice_size, add_inputs)
        got = y[active][:, y_offset : y_offset + slice_size]
        expected = ref[active][:, y_offset : y_offset + slice_size]
        if dtype == torch.float32:
            torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
        else:
            torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("edge", ["zero_rows", "zero_slice"])
def test_bmm_expand_slice_degenerate_edges(add_inputs, edge):
    from vllm_ascend.lora.punica_npu import _lora_bmm_expand_slice_op

    rows = 0 if edge == "zero_rows" else 4
    slice_size = 0 if edge == "zero_slice" else 24
    torch.manual_seed(3)
    x = torch.randn(rows, 32, dtype=torch.bfloat16)
    w = torch.randn(2, 1, max(slice_size, 1), 32, dtype=torch.bfloat16)
    y = torch.randn(rows, 64, dtype=torch.bfloat16)
    y_before = y.clone()
    indices = torch.full((rows,), -1, dtype=torch.int64)

    _lora_bmm_expand_slice_op(y, x, w, indices, 16, slice_size, add_inputs)

    assert torch.equal(y, y_before)


@pytest.mark.parametrize("pattern", ["all_active", "mixed", "all_inactive"])
@pytest.mark.parametrize("y_init", ["zeros", "random"])
def test_bmm_expand_slice_matches_fused_kernel_on_npu(pattern, y_init):
    """Direct comparison against the fused bgmv_expand on kernel-accepted
    shapes (rank <= slice width). The binding ignores add_inputs and always
    accumulates, so this pins the add_inputs=True semantics on real silicon.
    CPU-only environments skip; run on an idle NPU card."""
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("NPU not available")
    try:
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        torch.ops._C_ascend.bgmv_expand  # noqa: B018
    except (ImportError, AttributeError):
        pytest.skip("vllm_ascend C++ ops not registered")
    from vllm_ascend.lora.punica_npu import _lora_bmm_expand_slice_op

    indices_list = _INDEX_PATTERNS[pattern]
    rows = len(indices_list)
    rank = slice_size = 32
    y_offset, y_width = 16, 64
    torch.manual_seed(11)
    # The fused kernel reads x as fp32 (X_T=float in csrc/kernels/bgmv_expand.cpp);
    # the shrink buffer is fp32 in production, so feed fp32 x here.
    x = torch.randn(rows, rank, dtype=torch.float32, device="npu")
    w = torch.randn(2, 1, slice_size, rank, dtype=torch.bfloat16, device="npu")
    if y_init == "zeros":
        y = torch.zeros(rows, y_width, dtype=torch.bfloat16, device="npu")
    else:
        y = torch.randn(rows, y_width, dtype=torch.bfloat16, device="npu")
    indices = torch.tensor(indices_list, dtype=torch.int64, device="npu")

    y_kernel = y.clone()
    torch.ops._C_ascend.bgmv_expand(x, w, indices, y_kernel, y_offset, slice_size)
    y_fallback = y.clone()
    _lora_bmm_expand_slice_op(y_fallback, x, w, indices, y_offset, slice_size, True)

    inactive = (indices < 0).cpu()
    y_cpu = y.cpu()
    assert torch.equal(y_kernel.cpu()[inactive], y_cpu[inactive])
    assert torch.equal(y_fallback.cpu()[inactive], y_cpu[inactive])
    torch.testing.assert_close(y_fallback.cpu(), y_kernel.cpu(), rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# Dispatch routing: the semantics matrix above calls the fallback op directly,
# so these tests pin the wrapper-level guard that routes rank > slice width to
# it. Without them a broken guard (e.g. an inverted comparison) would leave the
# matrix green while production crashes on the fused kernel's TORCH_CHECK.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("add_inputs", [True, False])
def test_expand_slice_dispatch_routes_rank_gt_slice_to_fallback(is_prefill, add_inputs):
    from vllm_ascend.lora import punica_npu

    wrapper = _make_wrapper(is_prefill=is_prefill)
    wrapper._token_lora_indices = torch.tensor([0, -1, 1, 0])
    torch.manual_seed(3)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    w = torch.randn(2, 1, 24, 32, dtype=torch.bfloat16)
    y = torch.randn(4, 64, dtype=torch.bfloat16)
    y_before = y.clone()

    with patch.object(punica_npu, "_lora_bmm_expand_slice_op", wraps=punica_npu._lora_bmm_expand_slice_op) as op:
        wrapper._apply_expand(y, x, w, 16, 24, add_inputs)

    op.assert_called_once()
    wrapper.bgmv_expand_slice.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()
    # the real op ran: the inactive row is bit-identical on both write modes
    assert torch.equal(y[1], y_before[1])


@pytest.mark.parametrize(("rank", "slice_size"), [(32, 32), (16, 24)])
def test_expand_slice_dispatch_keeps_fused_path_at_rank_le_slice(rank, slice_size):
    wrapper = _make_wrapper()
    x = torch.randn(4, rank, dtype=torch.bfloat16)
    w = torch.randn(2, 1, slice_size, rank, dtype=torch.bfloat16)
    y = torch.zeros(4, 64, dtype=torch.bfloat16)

    with patch("vllm_ascend.lora.punica_npu._lora_bmm_expand_slice_op") as op:
        wrapper._apply_expand(y, x, w, 16, slice_size, True)

    op.assert_not_called()
    wrapper.bgmv_expand_slice.assert_called_once()


def test_expand_slice_dispatch_no_lora_prefill_short_circuits():
    wrapper = _make_wrapper(is_prefill=True, no_lora=True)
    torch.manual_seed(4)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    w = torch.randn(2, 1, 24, 32, dtype=torch.bfloat16)
    y = torch.randn(4, 64, dtype=torch.bfloat16)
    y_before = y.clone()

    with patch("vllm_ascend.lora.punica_npu._lora_bmm_expand_slice_op") as op:
        wrapper._apply_expand(y, x, w, 16, 24, False)

    op.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()
    assert torch.equal(y, y_before)
