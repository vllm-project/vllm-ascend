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
from unittest.mock import MagicMock, Mock, patch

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
    wrapper._token_lora_indices = torch.tensor([0, 1, 2, 3])
    wrapper._sampler_indices = torch.tensor([1, 0, 1, 0])
    wrapper.indices_len = [2, 2, 2, 2]
    return wrapper


@pytest.mark.parametrize(
    ("device_type", "max_lora_rank", "backend"),
    [
        (AscendDeviceType._310P, 8, lora_ops),
        (AscendDeviceType.A2, 1, torch_ops),
        (AscendDeviceType.A2, 128, torch_ops),
        (AscendDeviceType.A2, 256, torch_ops),
        (AscendDeviceType.A2, 16, lora_ops),
        (AscendDeviceType.A3, 1, triton_ops),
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
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    y = torch.zeros(2, 32, dtype=torch.bfloat16)
    a = (torch.ones(1, 8, 16, dtype=torch.bfloat16), torch.ones(1, 8, 16, dtype=torch.bfloat16))
    b = (torch.ones(1, 16, 8, dtype=torch.bfloat16), torch.ones(1, 16, 8, dtype=torch.bfloat16))
    wrapper.add_shrink((torch.zeros(2, 8), torch.zeros(2, 8)), x, a, 0.25)
    wrapper.add_expand(y, (torch.ones(2, 8), torch.ones(2, 8)), b, (16, 16), offset_start=0)
    assert wrapper._apply_shrink.call_count == 2
    assert wrapper._apply_expand.call_args_list[0].args[3] == 0
    assert wrapper._apply_expand.call_args_list[1].args[3] == 16
    assert wrapper._apply_expand.call_args_list[1].args[4] == 16


def test_add_lora_embedding_casts_input_to_fp32() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 16, dtype=torch.bfloat16)
    x = torch.ones(2, 8, dtype=torch.float16)
    weights = torch.ones(2, 16, 8, dtype=torch.bfloat16)
    wrapper.add_lora_embedding(y, x, weights)
    passed_x = wrapper.bgmv_expand.call_args.args[0]
    assert passed_x.dtype == torch.float32


def test_add_lora_embedding_prefill_uses_sgmv_expand() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=False)
    z = torch.ones(2, 16, dtype=torch.bfloat16)
    wrapper.add_lora_embedding(z.clone(), z[:, :8].contiguous(), torch.ones(2, 16, 8, dtype=torch.bfloat16))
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
    a = torch.ones(max_loras, num_experts, rank, in_f, dtype=torch.bfloat16)
    b = torch.ones(max_loras, num_experts, out_f, rank, dtype=torch.bfloat16)
    x = torch.ones(3, in_f, dtype=torch.bfloat16)
    y = torch.zeros(3, out_f + 16, dtype=torch.bfloat16)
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
        offset=16,
    )
    combined = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(combined, torch.tensor([1, -1, 7]))
    assert wrapper.bgmv_expand_slice.call_args.args[4:6] == (16, 32)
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

    ids, en, m = torch.tensor([0, 1, 0, 1, 1]), torch.tensor([1, 1]), torch.tensor([0, 0, 1, 1, -1])
    for bad_b, fs in ((torch.zeros((2, experts_b, 2, 16)), False), (b, True)):
        with pytest.raises(NotImplementedError, match="fully-sharded"):
            wrapper.add_lora_fused_moe(
                y,
                torch.ones(5, 16),
                (a,),
                (bad_b,),
                expert_ids=ids,
                adapter_enabled=en,
                token_lora_mapping=m,
                fully_sharded=fs,
            )


def test_add_lora_fused_moe_masks_disabled_adapter_rows() -> None:
    wrapper = _make_wrapper()
    a = torch.ones(2, 4, 8, 16, dtype=torch.bfloat16)
    b = torch.ones(2, 4, 16, 8, dtype=torch.bfloat16)
    wrapper.add_lora_fused_moe(
        torch.zeros(2, 16, dtype=torch.bfloat16),
        torch.ones(2, 16, dtype=torch.bfloat16),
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
    a = torch.ones(1, 1, 8, 16, dtype=torch.bfloat16)
    b = torch.ones(1, 1, 16, 8, dtype=torch.bfloat16)
    wrapper.add_lora_fused_moe(
        torch.zeros(2, 16, dtype=torch.bfloat16),
        torch.ones(2, 16, dtype=torch.bfloat16),
        (a,),
        (b,),
        expert_ids=torch.tensor([0, 0]),
        adapter_enabled=torch.tensor([1]),
        token_lora_mapping=torch.tensor([0, 0]),
        mul_routed_weight=True,
        topk_weights=torch.tensor([0.5, 1.5]),
    )
    delta = wrapper.bgmv_expand_slice.call_args.args[0]
    torch.testing.assert_close(delta, torch.tensor([[1.0] * 8, [3.0] * 8]))


def test_add_lora_logits_uses_sampler_indices() -> None:
    wrapper = _make_wrapper()
    y = torch.zeros(2, 16, dtype=torch.bfloat16)
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    a = torch.ones(3, 8, 16, dtype=torch.bfloat16)
    b = torch.ones(3, 16, 8, dtype=torch.bfloat16)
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


_BF16, _FP16, _FP32, _close = torch.bfloat16, torch.float16, torch.float32, torch.testing.assert_close
_f = lambda *s, v=0.0, dt=_BF16: torch.full(s, v, dtype=dt)


def _reg_wrapper(mp: pytest.MonkeyPatch, indices: list[int] | None = None, *, torch_backend: bool = False, **kw):
    w = _make_wrapper(**kw)
    w._single_lora_slot, w._single_lora_mask, w._lora_shrink_buffers, w._lora_triton_workspaces = False, None, {}, {}
    if torch_backend:
        w.bgmv_shrink, w.bgmv_expand = torch_ops.bgmv_shrink, torch_ops.bgmv_expand
        w.bgmv_expand_slice = torch_ops.bgmv_expand_slice
    if indices is not None:
        w._token_lora_indices = torch.tensor(indices, dtype=torch.long)
        w._sampler_indices, w.indices_len = w._token_lora_indices.clone(), [len(indices)] * 4
    w._wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    mp.setitem(lora_ops._LORA_WRAPPERS, w._wrapper_id, w)
    return w


@pytest.mark.parametrize("case", range(5))
def test_lora_linear_matmul_fallbacks_and_overflow_isolation(monkeypatch: pytest.MonkeyPatch, case: int) -> None:
    slices = ([32, 4, 12], [1], [32], [32], [32])[case]
    y_dt, l_dt, single = (_FP32 if case == 4 else _BF16), (_FP16 if case in (2, 3) else _BF16), (case == 2)
    slots, max_l = ([0, -1, 0, -1] if single else [0, 1, -1, 0]), (1 if single else 2)
    gen = torch.Generator().manual_seed(24803)
    x, y0 = torch.randn((4, 24), generator=gen, dtype=_BF16), torch.randn((4, sum(slices)), generator=gen, dtype=y_dt)
    y, w = y0.clone(), _reg_wrapper(monkeypatch, slots)
    la = [torch.randn((max_l, 1, 16, 24), generator=gen, dtype=l_dt) * 0.2 for _ in slices]
    lb = [torch.randn((max_l, 1, s, 16), generator=gen, dtype=l_dt) * 0.2 for s in slices]
    w._single_lora_mask = (w._token_lora_indices == 0).to(l_dt).unsqueeze(1) if single else None
    w._lora_linear_kernel = Mock(side_effect=AssertionError("must bypass C++ kernel"))
    lora_ops.lora_linear(w._wrapper_id, y, x, la, lb, 0.5, slices, None, None, True)
    ref = y0.clone()
    for r, s in ((r, s) for r, s in enumerate(slots) if s >= 0):
        cols = [((x[r].float() @ a[s, 0].float().t()) * 0.5) @ b[s, 0].float().t() for a, b in zip(la, lb)]
        ref[r] += torch.cat(cols).to(y_dt)
    _close(y, ref, atol=2e-2, rtol=2e-2)
    if case == 1:
        xo, yo = _f(4, 2560, v=1, dt=_FP16), _f(4, 1, v=2, dt=_FP16)
        ao, bo = _f(2, 1, 16, 2560, dt=_FP16), _f(2, 1, 1, 16, dt=_FP16)
        ao[0, 0, 0], ao[1, 0, 0], bo[0, 0, 0, 0], bo[1, 0, 0, 0] = 32.0, 0.001, 0.001, 0.5
        w2 = _reg_wrapper(monkeypatch, [-1, 1, -1, 0])
        lora_ops.lora_linear(w2._wrapper_id, yo, xo, [ao], [bo], 1.0, [1], None, None, True)
        assert torch.isfinite(yo).all() and torch.equal(yo[[0, 2]], _f(2, 1, v=2.0, dt=_FP16))
        _close(yo, torch.tensor([[2.0], [3.28], [2.0], [83.92]], dtype=_FP16), atol=0.5, rtol=1e-2)
        w2._token_lora_indices, yb, ab, bb = torch.tensor([-1, 1]), _f(2, 1, v=3.0), _f(2, 1, 2, 8), _f(2, 1, 1, 2)
        ab[0, 0, 0], bb[0, 0, 0, 0] = 1e20, 1.0
        w2._lora_linear_multi_matmul(yb, _f(2, 8, v=1e20), [ab], [bb], 1.0, [1], True)
        _close(yb, _f(2, 1, v=3.0), atol=0, rtol=0)


def test_fallback_guards_mixed_dtype_strided_padded_and_rank1(monkeypatch: pytest.MonkeyPatch) -> None:
    w, idx01, xc, ym = _make_wrapper(), torch.tensor([0, 1]), _f(2, 16), _f(2, 16, v=1.0)
    af, bf = _f(2, 2, 8, 16, dt=_FP16), _f(2, 2, 16, 8, dt=_FP16)
    xe, be, ye = _f(2, 8, dt=_FP32), _f(2, 16, 8, dt=_FP16), _f(2, 16, v=1.0)
    xc[:, 0], xc[:, 1], af[:, :, 0, 0], af[:, :, 0, 1], bf[:, :, :, 0] = 1.0, -1.0, 1.0 + 2.0**-10, 1.0, 1024.0
    w.add_lora_fused_moe(
        ym, xc, (af,), (bf,), expert_ids=idx01, adapter_enabled=torch.tensor([1, 1]), token_lora_mapping=idx01
    )
    xe[:, 0], xe[:, 1], be[:, :, 0], be[:, :, 1], w._token_lora_indices = 1024.0, -1024.0, 1.0 + 2.0**-10, 1.0, idx01
    w.add_lora_embedding(ye, xe, be)
    assert not (w.bgmv_shrink.called or w.bgmv_expand_slice.called or w.bgmv_expand.called)
    assert torch.equal(ym, _f(2, 16, v=2.0)) and torch.equal(ye, _f(2, 16, v=2.0))
    ws, xs = _reg_wrapper(monkeypatch, [0, -1]), (torch.arange(64, dtype=_BF16).view(2, 32) / 32.0)[:, :16]
    x16, a_s, b_s = _f(2, 16, v=1.0), _f(1, 1, 8, 16, v=0.25), _f(1, 1, 16, 8, v=0.5)
    yl, ye_b, yw = _f(2, 32, v=1.0), _f(2, 32, v=1.0), x16.clone()
    buf8, buf16, buf4 = (_f(2, 8, dt=_FP32),), (_f(2, 16, dt=_FP32),), (_f(2, 4, dt=_FP32),)
    ws.add_lora_linear(yl[:, :16], xs, (a_s,), (b_s,), 1.0, (16,))
    ws.add_shrink(buf8, xs, (a_s,), 1.0)
    ws.add_expand(ye_b[:, :16], buf8, (b_s,), (16,))
    ws.add_shrink(buf16, x16, (a_s,), 1.0)
    ws.add_expand(yw, buf16, (b_s,), (16,))
    _close(yw, torch.tensor([[17.0] * 16, [1.0] * 16], dtype=_BF16))
    with pytest.raises(ValueError, match="smaller than rank"):
        ws.add_shrink(buf4, x16, (a_s,), 1.0)
    with pytest.raises(ValueError, match="smaller than required width"):
        ws.add_expand(yw, buf4, (b_s,), (16,))
    e0, en1, m0 = torch.zeros(2, dtype=torch.long), torch.tensor([1]), torch.tensor([0, -1])
    ws.add_lora_fused_moe(
        _f(2, 32, v=1.0)[:, :16], xs, (a_s,), (b_s,), expert_ids=e0, adapter_enabled=en1, token_lora_mapping=m0
    )
    ws.add_lora_logits(_f(2, 32, v=1.0)[:, :16], xs, a_s.squeeze(1), b_s.squeeze(1), 1.0)
    ws.add_lora_logits(x16.clone(), _f(2, 24, v=1.0), _f(1, 8, 24, v=1.0), b_s[0] * 2, 1.0)
    ar, br, yr1, yr2, yr3 = _f(1, 1, 16, v=0.5), _f(1, 16, 1, v=0.25), _f(2, 16), _f(2, 16), _f(2, 16)
    ws.add_lora_linear(yr1, x16, (ar,), (br,), 1.0, (16,))
    ws.add_lora_fused_moe(
        yr2, x16, (ar[:, None],), (br[:, None],), expert_ids=e0, adapter_enabled=en1, token_lora_mapping=m0
    )
    ws.add_lora_logits(yr3, x16, ar, br, 1.0)
    exp_r1 = torch.tensor([[2.0] * 16, [0.0] * 16], dtype=_BF16)
    assert all(torch.allclose(yr, exp_r1) for yr in (yr1, yr2, yr3))
    assert not (ws.bgmv_shrink.called or ws.bgmv_expand.called or ws.bgmv_expand_slice.called)
    _close(yl[0, :16], torch.full((16,), 1.0 + xs[0].float().sum() * 0.25 * 8 * 0.5, dtype=_BF16))
    assert torch.equal(yl[1, :16], _f(16, v=1.0)) and torch.allclose(ye_b[:, :16], yl[:, :16])
    ws._sampler_indices = idx01
    for dt in (_FP16, _BF16):
        yp, ap, bp = _f(2, 24, v=1.0), _f(2, 16, 32, dt=dt), _f(2, 20, 16, dt=dt)
        ap[0, 0], ap[1, 0], bp[0, :, 0], bp[1, :, 0] = 1.0, 2.0, 0.25, 0.5
        ws.add_lora_logits(yp, _f(2, 32, v=1.0), ap, bp, 1.0)
        assert not (ws.bgmv_shrink.called or ws.bgmv_expand.called)
        _close(yp, torch.tensor([[9.0] * 20 + [1.0] * 4, [33.0] * 20 + [1.0] * 4], dtype=_BF16))


@pytest.mark.parametrize("spec", ["lin_buf", "lin", "log", "log_tb", "log_cb", "r_lin", "r_embt", "r_embm", "r_moe"])
def test_torch_fp16_overflow_and_residual_promotion_guards(monkeypatch: pytest.MonkeyPatch, spec: str) -> None:
    buf_log, is_res = spec.startswith("log_"), spec.startswith("r_")
    io_dt, b_dt = (_BF16 if buf_log else _FP16), (_BF16 if buf_log or spec == "r_embm" else _FP16)
    rank = 8 if spec == "log_cb" else 16 if spec == "r_embm" else 128
    tw = _reg_wrapper(monkeypatch, [0], use_torch_ops=spec not in ("log_cb", "r_embm"), torch_backend=not buf_log)
    xo, ao, bo = _f(1, 2560, v=1.0, dt=io_dt), _f(1, rank, 2560, dt=io_dt), _f(1, 16, rank, dt=b_dt)
    ao[0, 0], bo[0, :, 0] = 32.0, (1.0 if is_res else 1.0 / 1024.0)
    y, f16_b = _f(1, 16, v=-32768.0 if is_res else 2.0, dt=io_dt), _f(1, rank, dt=_FP16)
    e0 = torch.zeros(1, dtype=torch.long)
    if spec in ("lin_buf", "lin", "r_lin"):
        kw = {"buffer": (f16_b,), "add_inputs": True} if spec == "lin_buf" else {}
        tw.add_lora_linear(y, xo, (ao,), (bo,), 1.0, (16,), **kw)
    elif spec == "log" or buf_log:
        tw.add_lora_logits(y, xo, ao, bo, 1.0, **({"buffer": f16_b} if buf_log else {}))
        assert not buf_log or not tw.bgmv_shrink.called
    elif spec.startswith("r_emb"):
        tw.add_lora_embedding(y, torch.tensor([[81920.0] + [0.0] * (rank - 1)]), bo, add_inputs=True)
    else:
        tw.add_lora_fused_moe(
            y,
            xo,
            (ao[:, None],),
            (bo[:, None],),
            expert_ids=e0,
            adapter_enabled=torch.tensor([1]),
            token_lora_mapping=e0,
        )
    assert torch.isfinite(y).all()
    _close(y, _f(1, 16, v=49152.0 if is_res else 82.0, dt=io_dt), atol=512.0 if spec == "r_embm" else 1.0, rtol=1e-2)
    if spec == "log_tb":
        tw.bgmv_shrink, tw.bgmv_expand_slice, yk = torch_ops.bgmv_shrink, torch_ops.bgmv_expand_slice, _f(1, 16, v=1.0)
        ak, bk = (_f(1, 8, 16, v=0.25),), (_f(1, 16, 8, v=0.25),)
        tw.add_lora_linear(yk, _f(1, 16, v=1.0), ak, bk, 1.0, (16,), buffer=(_f(1, 8, dt=_FP32),), add_inputs=True)
        _close(yk, _f(1, 16, v=9.0))


@pytest.mark.parametrize("case", range(3))
def test_sharded_lora_mcp_and_overwrite_capture_narrow_fallbacks(monkeypatch: pytest.MonkeyPatch, case: int) -> None:
    import vllm.lora.layers.column_parallel_linear as cp_mod

    tp, slices, lr = (2, (24, 24), 16) if case < 2 else (4, (12, 12), 2)
    bsc, l_dt, bval = ((0.125, 0.25) if case < 2 else (0.5, 1.0)), (_FP16 if case == 1 else _BF16), float(case > 0)
    fr, x, w = lr * tp, _f(2, 64, v=1.0), _reg_wrapper(monkeypatch, [0, -1])
    w.bgmv_shrink = Mock(side_effect=AssertionError("no C++ shrink")) if l_dt == _FP16 else torch_ops.bgmv_shrink
    w.bgmv_expand_slice = Mock(side_effect=AssertionError("no C++ expand"))
    lyr = object.__new__(cp_mod.MergedColumnParallelLinearWithShardedLoRA)
    qm = SimpleNamespace(apply=lambda _b, _x, _bi: _f(2, sum(slices), v=bval))
    torch.nn.Module.__init__(lyr)
    lyr.__dict__.update(lora_config=SimpleNamespace(fully_sharded_loras=True), base_layer=SimpleNamespace())
    lyr.__dict__.update(n_slices=2, output_slices=slices, punica_wrapper=w, _get_quant_method=lambda: qm)
    lyr.lora_a_stacked = tuple(_f(1, 1, lr, 64, v=s, dt=l_dt) for s in (0.25, 0.5))
    lyr.lora_b_stacked = tuple(_f(1, 1, slices[i], fr, v=bsc[i], dt=l_dt) for i in range(2))
    ag = Mock(side_effect=lambda t: torch.cat([t] * tp, dim=-1))
    monkeypatch.setattr(cp_mod, "tensor_model_parallel_all_gather", ag)
    monkeypatch.setattr(cp_mod, "current_platform", SimpleNamespace(can_update_inplace=lambda: True))
    exp_y = torch.tensor([[bval + 64.0] * slices[0] + [bval + 256.0] * slices[1], [bval] * sum(slices)], dtype=_BF16)
    assert _close(lyr.apply(x), exp_y) is None and ag.call_count == 1
    if case == 2:
        yl = _f(2, 24, v=1.0)
        w.add_lora_linear(yl, x, tuple(_f(1, 1, fr, 64, v=s) for s in (0.25, 0.5)), lyr.lora_b_stacked, 1.0, slices)
        _close(yl, torch.tensor([[65.0] * 12 + [257.0] * 12, [1.0] * 24], dtype=_BF16))
    if case != 0:
        return
    wm, ym, am, bm = _make_wrapper(), _f(2, 16, v=3.0, dt=_FP16), (_f(1, 1, 8, 16, v=0.25),), (_f(1, 1, 16, 8, v=0.5),)
    e0, en1, m0 = torch.zeros(2, dtype=torch.long), torch.tensor([1]), torch.tensor([0, -1])
    wm.bgmv_shrink = Mock(side_effect=AssertionError("must use _torch_project"))
    monkeypatch.setattr(torch_ops, "bgmv_expand_slice", Mock(side_effect=AssertionError("must use _torch_project")))
    with patch.object(triton_ops, "_torch_project", wraps=triton_ops._torch_project) as p_spy:
        wm.add_lora_fused_moe(
            ym, _f(2, 16, v=1.0, dt=_FP16), am, bm, expert_ids=e0, adapter_enabled=en1, token_lora_mapping=m0
        )
    assert p_spy.call_count == 2 and _close(ym, torch.tensor([[19.0] * 16, [3.0] * 16], dtype=_FP16)) is None
    w.bgmv_expand = Mock(side_effect=AssertionError("AscendC expand ignores add_inputs=False"))
    for single in (False, True):
        w._single_lora_slot, sn = single, (1 if single else 2)
        w._single_lora_mask = torch.tensor([[1.0], [0.0]], dtype=_BF16) if single else None
        ao, bo = (_f(sn, 1, 8, 16, v=0.5),), (_f(sn, 1, 4, 8, v=0.25),)
        for pa, pb in ((None, None), *([(ao[0], bo[0].transpose(-1, -2).contiguous())] if single else [])):
            yo = _f(2, 4, v=-7.0)
            w._lora_linear_matmul(yo, _f(2, 16, v=1.0), ao, bo, 1.0, (4,), pa, pb, False)
            _close(yo, torch.tensor([[16.0] * 4, [-7.0] * 4], dtype=_BF16))
    xn, an, bn, sk, ek = _f(2, 16), _f(1, 1, 16, 16), _f(1, 1, 1, 16), MagicMock(), MagicMock()
    xn[:, 0], xn[:, 1], an[0, 0, 0, 0], an[0, 0, 0, 1] = 256, 1, 1, 1
    an[0, 0, 1, 0], bn[0, 0, 0, 0], bn[0, 0, 0, 1] = 1, 1, -1
    for k, v in (("_HAS_TRITON", True), ("_lora_is_capturing", lambda: True), ("_lora_shrink_splitk_kernel", sk)):
        monkeypatch.setattr(lora_ops, k, v, raising=False)
    monkeypatch.setattr(lora_ops, "_lora_expand_kernel", ek, raising=False)
    for pb in (None, bn.transpose(-1, -2).contiguous()):
        yn = _f(2, 1, v=2.0)
        w.add_lora_linear(yn, xn, (an,), (bn,), 1.0, (1,), packed_lora_b=pb)
        assert not (sk.__getitem__.called or ek.__getitem__.called) and torch.equal(
            yn, torch.tensor([[3.0], [2.0]], dtype=_BF16)
        )
    monkeypatch.setattr(lora_ops, "_lora_is_capturing", lambda: False)
    w._single_lora_slot, w._single_lora_mask, b16 = False, None, (_f(1, 1, 16, 16, v=0.5),)
    ye_ow, yf, x_fp = _f(2, 20, v=-4), _f(2, 16, v=1, dt=_FP32), _f(2, 16, v=1, dt=_FP32)
    w.add_lora_embedding(ye_ow, x_fp, b16[0], add_inputs=False)
    w.bgmv_shrink = Mock(side_effect=AssertionError("FP32 logits must bypass C++ shrink"))
    w.add_lora_logits(yf, x_fp, _f(1, 8, 16, v=1.0, dt=_FP32), _f(1, 16, 8, v=1.0, dt=_FP32), 0.5)
    _close(ye_ow, torch.tensor([[8.0] * 16 + [0.0] * 4, [-4.0] * 20], dtype=_BF16))
    _close(yf, torch.tensor([[65.0] * 16, [1.0] * 16]))
    tw_bf = _reg_wrapper(monkeypatch, [0, -1], use_torch_ops=True, torch_backend=True)
    buf, yb, ye = (_f(2, 16, dt=_FP32),), _f(2, 16, v=2.0), _f(2, 16, v=5.0)
    with patch.object(triton_ops, "_torch_project", wraps=triton_ops._torch_project) as bf_spy:
        tw_bf.add_shrink(buf, _f(2, 32, v=1.0), (_f(1, 1, 16, 32, v=0.25),), 1.0)
        tw_bf.add_expand(yb, buf, b16, (16,), add_inputs=True)
        tw_bf.add_lora_embedding(ye, x_fp, b16[0], add_inputs=True)
    assert (
        bf_spy.call_count == 3
        and torch.equal(yb, torch.tensor([[66.0] * 16, [2.0] * 16], dtype=_BF16))
        and torch.equal(ye, torch.tensor([[13.0] * 16, [5.0] * 16], dtype=_BF16))
    )
