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
from vllm.lora.layers import LoRAMapping
from vllm.lora.ops import torch_ops

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU


@pytest.fixture(autouse=True)
def _reset_npu_capture_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate Punica tests from earlier xdist tests that leave torch.npu capture mocked True."""
    if hasattr(torch, "npu"):
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)


def _fake_c_ascend_lora_ops(**overrides):
    ops = {
        "bgmv_shrink": Mock(),
        "bgmv_expand": Mock(),
        "sgmv_shrink": Mock(),
        "sgmv_expand": Mock(),
    }
    ops.update(overrides)
    return patch.object(torch.ops, "_C_ascend", SimpleNamespace(**ops), create=True)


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
        # Captured prefill routes to fixed-shape per-token BGMV on all backends
        # so replay with changed segment counts cannot read stale segments.
        (True, True, "decode", "decode"),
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
        _fake_c_ascend_lora_ops(),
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
        wrapper._apply_shrink(
            torch.zeros(2, 8, dtype=torch.float32),
            torch.ones(2, 16, dtype=torch.bfloat16),
            torch.ones(2, 8, 16, dtype=torch.bfloat16),
            1.0,
        )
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


def _make_ascend_direct_wrapper(
    *,
    is_prefill: bool = False,
    no_lora: bool = False,
    max_tokens: int = 8,
    max_loras: int = 2,
    lora_dtype: torch.dtype = torch.bfloat16,
    fully_sharded_loras: bool = False,
) -> PunicaWrapperNPU:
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
        _fake_c_ascend_lora_ops(),
    ):
        wrapper = PunicaWrapperNPU(
            max_tokens,
            max_tokens,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=16,
                max_loras=max_loras,
                fully_sharded_loras=fully_sharded_loras,
                lora_dtype=lora_dtype,
            ),
        )
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = no_lora
    if not no_lora:
        wrapper._token_lora_indices[:2].copy_(torch.tensor([0, -1], dtype=torch.long))
        wrapper.indices_len = [2, 2, 2, 2]
        wrapper._seq_start_locs[:2].copy_(torch.tensor([0, 1], dtype=torch.long))
        wrapper._seq_lengths[:2].copy_(torch.tensor([1, 1], dtype=torch.long))
        wrapper._lora_indices_per_batch[:2].copy_(torch.tensor([0, -1], dtype=torch.long))
        wrapper.batch_size = 2
        wrapper.token_nums = 2
    return wrapper


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_prefill", [True, False])
def test_a5_missing_native_ops_pairs_shrink_and_expand_for_variable_slices(
    dtype: torch.dtype,
    is_prefill: bool,
) -> None:
    """When _C_ascend direct LoRA ops are absent (e.g. Atlas A5), Punica must fall back end-to-end."""
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType.A5,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            4,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=16,
                max_loras=2,
                fully_sharded_loras=True,
                lora_dtype=dtype,
            ),
        )
    assert wrapper._use_torch_ops is True
    assert wrapper.bgmv_shrink is torch_ops.bgmv_shrink
    assert wrapper.sgmv_shrink is torch_ops.sgmv_shrink

    mapping = LoRAMapping(index_mapping=[1, 0, 2], prompt_mapping=[1, 0, 2], is_prefill=is_prefill)
    wrapper.update_metadata(mapping, [1, 2], max_loras=2, vocab_size=32)

    output_slices = (256, 4, 12)
    rank, hidden = 16, 32
    scale = 0.5
    rng = torch.Generator().manual_seed(25391)
    # Physical batch has 4 rows while live mapping has 3 tokens (row 3 is padding),
    # verifying padded prefill does not crash upstream torch_ops SGMV repeat_interleave.
    x = torch.randn((4, hidden), generator=rng, dtype=dtype) * 0.25
    y = torch.full((4, sum(output_slices)), 1.5, dtype=dtype)
    y_init = y.clone()
    lora_a = tuple(torch.randn((2, 1, rank, hidden), generator=rng, dtype=dtype) * 0.25 for _ in output_slices)
    lora_b = tuple(torch.randn((2, 1, s, rank), generator=rng, dtype=dtype) * 0.25 for s in output_slices)

    wrapper.add_lora_linear(y, x, lora_a, lora_b, scale, output_slices)

    slots = [0, -1, 1, -1]
    offset = 0
    for slice_idx, slice_size in enumerate(output_slices):
        for row, slot in enumerate(slots):
            got = y[row, offset : offset + slice_size]
            if slot < 0:
                assert torch.equal(got, y_init[row, offset : offset + slice_size])
            else:
                shrink_ref = (x[row].float() @ lora_a[slice_idx][slot, 0].float().t()) * scale
                delta_ref = shrink_ref @ lora_b[slice_idx][slot, 0].float().t()
                expected = (y_init[row, offset : offset + slice_size].float() + delta_ref).to(dtype)
                torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)
        offset += slice_size

    if dtype == torch.bfloat16:
        # Strict BF16 cancellation regression on the PyTorch backend through the
        # full single-slot non-sharded add_lora_linear path (A5 max_loras=1,
        # variable slices (256, 4, 12)): routing to BF16 _lora_linear_matmul would
        # round shrink 1.001953125 to 1.0 and produce 0.0 instead of 1.0.
        with (
            patch(
                "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A5),
            ),
            patch(
                "vllm_ascend.lora.punica_npu.get_ascend_device_type",
                return_value=AscendDeviceType.A5,
            ),
            patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
            patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
        ):
            single_a5 = PunicaWrapperNPU(
                8,
                4,
                torch.device("cpu"),
                lora_config=SimpleNamespace(
                    max_lora_rank=16,
                    max_loras=1,
                    fully_sharded_loras=False,
                    lora_dtype=torch.bfloat16,
                ),
            )
        single_a5.update_metadata(
            LoRAMapping(index_mapping=[1, 0], prompt_mapping=[1, 0], is_prefill=is_prefill),
            [1],
            max_loras=1,
            vocab_size=32,
        )
        x_c = torch.zeros((2, 16), dtype=torch.bfloat16)
        x_c[0, 0] = 1.0
        x_c[0, 1] = 1.0
        a_c = torch.zeros((1, 1, 16, 16), dtype=torch.bfloat16)
        a_c[0, 0, 0, 0] = 1.0
        a_c[0, 0, 0, 1] = 1.0 / 512.0
        a_c[0, 0, 1, 0] = 1.0
        b_small = torch.zeros((1, 1, 4, 16), dtype=torch.bfloat16)
        b_small[0, 0, 0, 0] = 512.0
        b_small[0, 0, 0, 1] = -512.0
        b_pad0 = torch.zeros((1, 1, 256, 16), dtype=torch.bfloat16)
        b_pad2 = torch.zeros((1, 1, 12, 16), dtype=torch.bfloat16)
        y_c = torch.zeros((2, 272), dtype=torch.bfloat16)
        single_a5.add_lora_linear(y_c, x_c, (a_c, a_c, a_c), (b_pad0, b_small, b_pad2), 1.0, (256, 4, 12))
        assert y_c[0, 256].item() == pytest.approx(1.0, abs=0.0)
        assert torch.equal(y_c[1], torch.zeros(272, dtype=torch.bfloat16))

        # A2/A3 single-slot multi-slice packed high-rank (rank=128 -> _use_torch_ops=True)
        # must also route to the chunked FP32 kernel path instead of BF16 packed matmul.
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
            _fake_c_ascend_lora_ops(),
        ):
            high_rank_a2 = PunicaWrapperNPU(
                8,
                4,
                torch.device("cpu"),
                lora_config=SimpleNamespace(
                    max_lora_rank=128,
                    max_loras=1,
                    fully_sharded_loras=False,
                    lora_dtype=torch.bfloat16,
                ),
            )
        assert high_rank_a2._use_torch_ops is True and high_rank_a2._single_lora_slot is True
        high_rank_a2.update_metadata(
            LoRAMapping(index_mapping=[1, 0], prompt_mapping=[1, 0], is_prefill=is_prefill),
            [1],
            max_loras=1,
            vocab_size=32,
        )
        a_128_0 = torch.zeros((1, 1, 128, 16), dtype=torch.bfloat16)
        a_128_0[0, 0, 0, 0] = 1.0
        a_128_0[0, 0, 0, 1] = 1.0 / 512.0
        a_128_0[0, 0, 1, 0] = 1.0
        a_128_1 = torch.zeros((1, 1, 128, 16), dtype=torch.bfloat16)
        a_128_1[0, 0, 0, 0] = 1.0
        a_128_1[0, 0, 0, 1] = 1.0 / 256.0
        a_128_1[0, 0, 1, 0] = 1.0
        b_128_0 = torch.zeros((1, 1, 16, 128), dtype=torch.bfloat16)
        b_128_0[0, 0, 0, 0] = 512.0
        b_128_0[0, 0, 0, 1] = -512.0
        b_128_1 = torch.zeros((1, 1, 16, 128), dtype=torch.bfloat16)
        b_128_1[0, 0, 0, 0] = 512.0
        b_128_1[0, 0, 0, 1] = -512.0
        packed_a_128 = torch.cat([a_128_0, a_128_1], dim=2).contiguous()
        packed_b_128 = torch.zeros((1, 1, 256, 32), dtype=torch.bfloat16)
        packed_b_128[0, 0, :128, :16] = b_128_0[0, 0].transpose(0, 1)
        packed_b_128[0, 0, 128:, 16:] = b_128_1[0, 0].transpose(0, 1)
        y_128 = torch.zeros((2, 32), dtype=torch.bfloat16)
        high_rank_a2.add_lora_linear(
            y_128,
            x_c,
            (a_128_0, a_128_1),
            (b_128_0, b_128_1),
            1.0,
            (16, 16),
            packed_lora_a=packed_a_128,
            packed_lora_b=packed_b_128,
        )
        assert y_128[0, 0].item() == pytest.approx(1.0, abs=0.0)
        assert y_128[0, 16].item() == pytest.approx(2.0, abs=0.0)
        assert torch.equal(y_128[1], torch.zeros(32, dtype=torch.bfloat16))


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
    wrapper = _make_ascend_direct_wrapper(is_prefill=is_prefill)
    y = torch.zeros((2, sum(output_slices)), dtype=torch.bfloat16)
    x = torch.randn((2, rank), dtype=torch.float32)
    native_bgmv = Mock()
    native_sgmv = Mock()
    offset = 0
    with _fake_c_ascend_lora_ops(bgmv_expand=native_bgmv, sgmv_expand=native_sgmv):
        for slice_size, expect_fb in zip(output_slices, expect_fallback_slices):
            w_t_all = torch.randn((1, slice_size, rank), dtype=torch.bfloat16)
            native_bgmv.reset_mock()
            native_sgmv.reset_mock()
            wrapper._apply_expand(y, x, w_t_all, offset, slice_size, add_inputs=True)
            if expect_fb:
                native_bgmv.assert_not_called()
                native_sgmv.assert_not_called()
                expected = (x[0:1].float() @ w_t_all[0].float().t()).to(torch.bfloat16)
                torch.testing.assert_close(y[0:1, offset : offset + slice_size], expected, atol=1e-2, rtol=1e-2)
                assert torch.equal(
                    y[1:2, offset : offset + slice_size], torch.zeros((1, slice_size), dtype=torch.bfloat16)
                )
            else:
                called = native_sgmv if is_prefill else native_bgmv
                called.assert_called_once()
            offset += slice_size


@pytest.mark.parametrize(
    "case",
    ["valid", "mixed_dtype", "x_non_contig", "w_non_contig", "y_non_contig", "hidden_le_rank", "hidden_unaligned"],
)
def test_apply_shrink_guards_dtype_stride_and_shape(case: str) -> None:
    wrapper = _make_ascend_direct_wrapper(is_prefill=False)
    wrapper._token_lora_indices[:2].copy_(torch.tensor([0, 1], dtype=torch.long))
    # Use 16-aligned equal dimensions for hidden_le_rank so it isolates x.size(1) > y.size(1)
    # independently of the 16-element alignment guard.
    rank = 16 if case == "hidden_le_rank" else 8
    hidden = 16 if case == "hidden_le_rank" else (17 if case == "hidden_unaligned" else 32)
    scale = 0.5

    full_x = torch.arange(1, 2 * (hidden * 2) + 1, dtype=torch.bfloat16).reshape(2, hidden * 2) * 0.01
    x = full_x[:, :hidden] if case == "x_non_contig" else full_x[:, :hidden].contiguous()
    if case == "hidden_unaligned":
        # Only the unaligned 17th element contributes so a 32-byte truncated DataCopy would read 0.
        x = torch.zeros((2, hidden), dtype=torch.bfloat16)
        x[:, -1] = 2.0
    if case == "x_non_contig":
        assert not x.is_contiguous()

    w_dtype = torch.float16 if case == "mixed_dtype" else torch.bfloat16
    full_w = torch.randn((2, rank, hidden * 2), dtype=w_dtype) * 0.25
    w_t_all = full_w[:, :, :hidden] if case == "w_non_contig" else full_w[:, :, :hidden].contiguous()
    if case == "hidden_unaligned":
        w_t_all = torch.zeros((2, rank, hidden), dtype=w_dtype)
        w_t_all[0, :, -1] = 1.0
        w_t_all[1, :, -1] = -1.5
    if case == "w_non_contig":
        assert not w_t_all.is_contiguous()

    full_y = torch.full((2, rank * 2), -7.0, dtype=torch.float32)
    y = full_y[:, :rank] if case == "y_non_contig" else torch.full((2, rank), -7.0, dtype=torch.float32)
    if case == "y_non_contig":
        assert not y.is_contiguous()

    native_bgmv_shrink = Mock()
    with _fake_c_ascend_lora_ops(bgmv_shrink=native_bgmv_shrink):
        wrapper._apply_shrink(y, x, w_t_all, scale)

    if case == "valid":
        native_bgmv_shrink.assert_called_once()
        return

    native_bgmv_shrink.assert_not_called()
    for row, slot in enumerate((0, 1)):
        expected = (x[row].float() @ w_t_all[slot].float().t()) * scale
        torch.testing.assert_close(y[row], expected, atol=1e-4, rtol=1e-4)
    if case == "y_non_contig":
        assert torch.equal(full_y[:, rank:], torch.full((2, rank), -7.0, dtype=torch.float32))


@pytest.mark.parametrize("rank", [1, 4, 8])
@pytest.mark.parametrize("is_prefill", [True, False])
def test_atlas_300i_duo_shrink_guards_fp32_output_alignment(rank: int, is_prefill: bool) -> None:
    """Atlas 300I DUO direct shrink uses 32-byte FP32 DataCopy, requiring rank % 8 == 0."""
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
        _fake_c_ascend_lora_ops(),
    ):
        wrapper = PunicaWrapperNPU(
            4,
            4,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=16,
                max_loras=2,
                fully_sharded_loras=False,
                lora_dtype=torch.float16,
            ),
        )
    mapping = LoRAMapping(index_mapping=[1, 0], prompt_mapping=[1, 0], is_prefill=is_prefill)
    wrapper.update_metadata(mapping, [1], max_loras=2, vocab_size=32)

    x = torch.arange(1, 33, dtype=torch.float16).reshape(2, 16) * 0.1
    w = torch.full((2, 1, rank, 16), 0.25, dtype=torch.float16)
    y = torch.full((2, rank), -3.0, dtype=torch.float32)
    native_bgmv = Mock()
    native_sgmv = Mock()
    with _fake_c_ascend_lora_ops(bgmv_shrink=native_bgmv, sgmv_shrink=native_sgmv):
        wrapper._apply_shrink(y, x, w, 0.5)

    if rank % 8 == 0:
        (native_sgmv if is_prefill else native_bgmv).assert_called_once()
    else:
        native_bgmv.assert_not_called()
        native_sgmv.assert_not_called()
        expected_row0 = (x[0].float() @ w[0, 0].float().t()) * 0.5
        torch.testing.assert_close(y[0], expected_row0, atol=1e-4, rtol=1e-4)
        assert torch.equal(y[1], torch.zeros(rank, dtype=torch.float32))


def test_padding_tail_invalidation_and_static_graph_replay_transitions() -> None:
    """Real update_metadata + add_lora_linear across 4->2->3->no_lora->active padded batches."""
    wrapper = _make_ascend_direct_wrapper(is_prefill=False, no_lora=True, max_tokens=6, max_loras=2)
    assert torch.equal(wrapper._token_lora_indices, torch.full((6,), -1, dtype=torch.long))
    assert torch.equal(wrapper._sampler_indices, torch.full((6,), -1, dtype=torch.long))
    token_ptr = wrapper._token_lora_indices.data_ptr()
    sampler_ptr = wrapper._sampler_indices.data_ptr()
    seq_ptr = wrapper._seq_lengths.data_ptr()
    batch_lora_ptr = wrapper._lora_indices_per_batch.data_ptr()

    # Force fallback for both shrink (mixed dtype) and expand (unaligned slice 4)
    # so the entire padded batch executes real PyTorch compute with zero mocks.
    rank, hidden, out_size, scale = 8, 16, 4, 0.5
    rng = torch.Generator().manual_seed(77)
    x_pad = torch.randn((4, hidden), generator=rng, dtype=torch.bfloat16) * 0.25
    lora_a = (torch.randn((2, 1, rank, hidden), generator=rng, dtype=torch.float16) * 0.25,)
    lora_b = (torch.randn((2, 1, out_size, rank), generator=rng, dtype=torch.float16) * 0.25,)

    def _run_step(index_mapping: list[int], expected_slots: list[int], *, is_prefill: bool = False) -> None:
        mapping = LoRAMapping(index_mapping=index_mapping, prompt_mapping=index_mapping, is_prefill=is_prefill)
        wrapper.update_metadata(mapping, [1, 2], max_loras=2, vocab_size=32)
        assert wrapper._token_lora_indices.data_ptr() == token_ptr
        assert wrapper._sampler_indices.data_ptr() == sampler_ptr
        assert wrapper._seq_lengths.data_ptr() == seq_ptr
        assert wrapper._lora_indices_per_batch.data_ptr() == batch_lora_ptr
        assert torch.equal(wrapper._token_lora_indices[:4], torch.tensor(expected_slots, dtype=torch.long))

        y = torch.full((4, out_size), 3.0, dtype=torch.bfloat16)
        y_init = y.clone()
        forbidden = Mock(side_effect=AssertionError("native AscendC kernel must not run on fallback step"))
        with _fake_c_ascend_lora_ops(
            bgmv_shrink=forbidden, bgmv_expand=forbidden, sgmv_shrink=forbidden, sgmv_expand=forbidden
        ):
            wrapper.add_lora_linear(y, x_pad, lora_a, lora_b, scale, (out_size,))
        for row, slot in enumerate(expected_slots):
            if slot < 0:
                assert torch.equal(y[row], y_init[row])
            else:
                shrink_ref = (x_pad[row].float() @ lora_a[0][slot, 0].float().t()) * scale
                expected = (y_init[row].float() + shrink_ref @ lora_b[0][slot, 0].float().t()).to(torch.bfloat16)
                torch.testing.assert_close(y[row], expected, atol=2e-2, rtol=2e-2)

    # 4 -> 2 -> 3 -> no_lora -> active (including is_prefill=True as ModelRunner sets it)
    _run_step([1, 2, 1, 2], [0, 1, 0, 1], is_prefill=True)
    assert torch.equal(wrapper._sampler_indices[:4], torch.tensor([0, 1, 0, 1], dtype=torch.long))
    # Prefill 4 -> Prefill 2 must clear retired segment metadata [2:4]
    _run_step([1, 0], [0, -1, -1, -1], is_prefill=True)
    assert torch.equal(wrapper._sampler_indices[:4], torch.tensor([0, -1, -1, -1], dtype=torch.long))
    assert torch.equal(wrapper._seq_lengths[2:4], torch.zeros(2, dtype=torch.long))
    assert torch.equal(wrapper._lora_indices_per_batch[2:4], torch.full((2,), -1, dtype=torch.long))
    _run_step([2, 0, 1], [1, -1, 0, -1], is_prefill=False)
    assert torch.equal(wrapper._sampler_indices[:4], torch.tensor([1, -1, 0, -1], dtype=torch.long))
    assert torch.equal(wrapper._seq_lengths[:2], torch.zeros(2, dtype=torch.long))
    assert torch.equal(wrapper._lora_indices_per_batch[:2], torch.full((2,), -1, dtype=torch.long))
    _run_step([0, 0], [-1, -1, -1, -1], is_prefill=False)
    _run_step([2, 1], [1, 0, -1, -1], is_prefill=True)

    # Single-slot mask must also initialize to 0 and clear retired rows in place on 4 -> 2 -> 3.
    single_wrapper = _make_ascend_direct_wrapper(is_prefill=False, no_lora=True, max_tokens=6, max_loras=1)
    assert single_wrapper._single_lora_mask is not None
    assert torch.equal(single_wrapper._single_lora_mask, torch.zeros((6, 1), dtype=torch.bfloat16))
    mask_ptr = single_wrapper._single_lora_mask.data_ptr()
    single_wrapper.update_metadata(LoRAMapping([1, 0, 1, 1], [1, 0, 1, 1], is_prefill=False), [1], 1, 32)
    single_wrapper.update_metadata(LoRAMapping([1, 0], [1, 0], is_prefill=False), [1], 1, 32)
    assert single_wrapper._single_lora_mask.data_ptr() == mask_ptr
    assert torch.equal(
        single_wrapper._single_lora_mask[:4], torch.tensor([[1.0], [0.0], [0.0], [0.0]], dtype=torch.bfloat16)
    )
    single_wrapper.update_metadata(LoRAMapping([0, 1, 1], [0, 1, 1], is_prefill=False), [1], 1, 32)
    assert single_wrapper._single_lora_mask.data_ptr() == mask_ptr
    assert torch.equal(
        single_wrapper._single_lora_mask[:4], torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.bfloat16)
    )

    # Sharded token context must disable SGMV on native AscendC backend and block Triton on non-zero offset.
    native_bgmv = Mock()
    native_sgmv = Mock(side_effect=AssertionError("sharded token context must not invoke SGMV"))
    single_wrapper.is_prefill = True
    single_wrapper.no_lora = False
    with (
        _fake_c_ascend_lora_ops(bgmv_shrink=native_bgmv, sgmv_shrink=native_sgmv),
        single_wrapper.sharded_token_context(2),
    ):
        single_wrapper._apply_shrink(
            torch.zeros((2, 8), dtype=torch.float32),
            torch.ones((2, 16), dtype=torch.bfloat16),
            torch.ones((1, 1, 8, 16), dtype=torch.bfloat16),
            1.0,
        )
    native_bgmv.assert_called_once()
    assert torch.equal(native_bgmv.call_args.args[2], torch.tensor([0, -1], dtype=torch.long))
    with (
        patch.object(
            lora_ops, "_try_lora_linear_triton", side_effect=AssertionError("non-zero token offset must skip Triton")
        ),
        single_wrapper.sharded_token_context(2),
    ):
        y_off = torch.zeros((2, 16), dtype=torch.bfloat16)
        single_wrapper.add_lora_linear(
            y_off,
            torch.ones((2, 16), dtype=torch.bfloat16),
            (torch.ones((1, 1, 8, 16), dtype=torch.bfloat16),),
            (torch.ones((1, 1, 16, 8), dtype=torch.bfloat16),),
            1.0,
            (16,),
        )
    assert torch.equal(y_off[1], torch.zeros(16, dtype=torch.bfloat16))

    # Also verify out-of-bounds positive slot indices are safely ignored in fallback.
    wrapper._token_lora_indices[:2].copy_(torch.tensor([0, 99], dtype=torch.long))
    y_oob = torch.full((2, out_size), 5.0, dtype=torch.bfloat16)
    buf_oob = torch.full((2, rank), 9.0, dtype=torch.float32)
    wrapper._shrink_slice_fallback(buf_oob, x_pad[:2], lora_a[0], scale)
    assert torch.equal(buf_oob[1], torch.zeros(rank, dtype=torch.float32))
    wrapper._expand_slice_fallback(y_oob, buf_oob, lora_b[0], 0, out_size, add_inputs=False)
    assert torch.equal(y_oob[1], torch.full((out_size,), 5.0, dtype=torch.bfloat16))


def test_add_lora_linear_forwards_add_inputs_false_with_and_without_buffer() -> None:
    wrapper = _make_ascend_direct_wrapper(is_prefill=False, max_tokens=4, max_loras=2)
    mapping = LoRAMapping(index_mapping=[1, 0], prompt_mapping=[1, 0], is_prefill=False)
    wrapper.update_metadata(mapping, [1], max_loras=2, vocab_size=32)

    x = torch.ones((2, 16), dtype=torch.bfloat16)
    lora_a = (torch.full((1, 1, 8, 16), 0.25, dtype=torch.float16),)
    lora_b = (torch.full((1, 1, 4, 8), 0.5, dtype=torch.float16),)
    expected_row0 = torch.full((4,), 16.0 * 0.25 * 0.5 * 8 * 0.5, dtype=torch.bfloat16)

    y_no_buf = torch.full((2, 4), 11.0, dtype=torch.bfloat16)
    wrapper.add_lora_linear(y_no_buf, x, lora_a, lora_b, 0.5, (4,), add_inputs=False)
    torch.testing.assert_close(y_no_buf[0], expected_row0, atol=1e-2, rtol=1e-2)
    assert torch.equal(y_no_buf[1], torch.full((4,), 11.0, dtype=torch.bfloat16))

    y_with_buf = torch.full((2, 4), 11.0, dtype=torch.bfloat16)
    buf = (torch.zeros((2, 8), dtype=torch.float32),)
    wrapper.add_lora_linear(y_with_buf, x, lora_a, lora_b, 0.5, (4,), buffer=buf, add_inputs=False)
    torch.testing.assert_close(y_with_buf[0], expected_row0, atol=1e-2, rtol=1e-2)
    assert torch.equal(y_with_buf[1], torch.full((4,), 11.0, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "case",
    ["valid", "x_bf16", "w_dtype_mismatch", "y_non_contig", "x_non_contig", "w_non_contig"],
)
def test_apply_expand_guards_dtype_and_contiguity(case: str) -> None:
    wrapper = _make_ascend_direct_wrapper()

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
    native_bgmv_expand = Mock()
    with _fake_c_ascend_lora_ops(bgmv_expand=native_bgmv_expand):
        wrapper._apply_expand(y, x, w_t_all, 0, 16, add_inputs=True)
    if case == "valid":
        native_bgmv_expand.assert_called_once()
        return

    native_bgmv_expand.assert_not_called()
    expected_row0 = (y_before[0:1].float() + x[0:1].float() @ w_t_all[0].float().t()).to(torch.bfloat16)
    torch.testing.assert_close(y[0:1], expected_row0, atol=0.0, rtol=0.0)
    assert torch.equal(y[1:2], y_before[1:2])
    if case == "y_non_contig":
        assert torch.equal(full_y[:, 16:], torch.full((2, 16), 2.0, dtype=torch.bfloat16))


def test_apply_expand_fallback_preserves_fp32_cancellation_and_inactive_rows() -> None:
    wrapper = _make_ascend_direct_wrapper()

    # Row 0 exercises BF16 cancellation: casting x to BF16 before matmul would
    # round 1.001953125 to 1.0 and collapse the dot product to 0.0.
    x = torch.zeros((2, 8), dtype=torch.float32)
    x[0, 0] = 1.001953125
    x[0, 1] = 1.0
    x[1, :] = float("inf")
    w_t_all = torch.zeros((1, 1, 1, 8), dtype=torch.bfloat16)
    w_t_all[0, 0, 0, 0] = 1.0
    w_t_all[0, 0, 0, 1] = -1.0

    native_bgmv_expand = Mock()
    with _fake_c_ascend_lora_ops(bgmv_expand=native_bgmv_expand):
        for add_inputs, initial in ((True, 0.0), (False, 11.0)):
            y = torch.tensor([[initial, 5.0], [7.0, 9.0]], dtype=torch.bfloat16)
            wrapper._apply_expand(y, x, w_t_all, 0, 1, add_inputs=add_inputs)
            native_bgmv_expand.assert_not_called()
            assert y[0, 0].item() == pytest.approx(0.001953125, abs=0.0)
            assert y[0, 1].item() == 5.0
            assert torch.equal(y[1], torch.tensor([7.0, 9.0], dtype=torch.bfloat16))


def test_lora_linear_matmul_fp16_overflow_avoids_inactive_and_cross_slice_nan() -> None:
    wrapper = _make_wrapper(is_prefill=False, no_lora=False)
    wrapper._single_lora_mask = torch.tensor([[1.0], [0.0]], dtype=torch.float16)

    # Row 1 (inactive) carries a real non-finite inf value so multiplying by 0
    # in FP32 would still yield inf * 0 = NaN; only masked_fill_ keeps it finite.
    x = torch.zeros((2, 4096), dtype=torch.float16)
    x[0, :4] = 1.0
    x[1, 0] = float("inf")
    a_single = torch.ones((1, 1, 8, 4096), dtype=torch.float16)
    b_single = torch.full((1, 1, 16, 8), 0.25, dtype=torch.float16)

    # 1. Single-slice branch (with non-unit scale)
    y1 = torch.full((2, 16), 3.0, dtype=torch.float16)
    wrapper._lora_linear_matmul(y1, x, [a_single], [b_single], 0.5, [16], None, None, add_inputs=True)
    assert torch.equal(y1[1], torch.full((16,), 3.0, dtype=torch.float16))
    assert torch.allclose(y1[0], torch.full((16,), 7.0, dtype=torch.float16))

    # 2. Packed multi-slice branch: assert both inactive preservation AND exact active values.
    packed_a = torch.ones((1, 1, 16, 4096), dtype=torch.float16)
    packed_b = torch.zeros((1, 1, 16, 20), dtype=torch.float16)
    packed_b[0, 0, :8, :16] = 0.25
    packed_b[0, 0, 8:, 16:] = 0.5
    y2 = torch.full((2, 20), 2.0, dtype=torch.float16)
    wrapper._lora_linear_matmul(
        y2, x, [a_single, a_single], [b_single, b_single[:, :, :4]], 1.0, [16, 4], packed_a, packed_b, add_inputs=True
    )
    assert torch.equal(y2[1], torch.full((20,), 2.0, dtype=torch.float16))
    assert torch.allclose(y2[0, :16], torch.full((16,), 10.0, dtype=torch.float16))
    assert torch.allclose(y2[0, 16:20], torch.full((4,), 18.0, dtype=torch.float16))
    assert torch.isfinite(y2).all()

    # 3. Active-row intermediate FP16 shrink overflow (4096 * 16 = 65536 > 65504)
    # whose final delta fits in FP16 (8 * 65536 * (1/32) = 16384): FP32 accumulation
    # must keep the active slice finite and exact across both single-slice and
    # unpacked multi-slice paths without leaking into inactive rows or sibling slices.
    x_ov = torch.full((2, 4096), 16.0, dtype=torch.float16)
    x_ov[1, 0] = float("inf")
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
    empty_wrapper = _make_ascend_direct_wrapper(is_prefill=False, no_lora=False)
    empty_input = torch.empty((0, 16), dtype=torch.bfloat16)
    empty_buffer = (torch.empty((0, 8), dtype=torch.float32),)
    forbidden = Mock(side_effect=AssertionError("zero-token batch must return early"))
    with _fake_c_ascend_lora_ops(bgmv_shrink=forbidden, bgmv_expand=forbidden):
        empty_wrapper.add_shrink(empty_buffer, empty_input, (torch.empty((1, 1, 8, 16), dtype=torch.bfloat16),), 1.0)
        empty_wrapper.add_expand(empty_input, empty_buffer, (torch.empty((1, 1, 16, 8), dtype=torch.bfloat16),), (16,))


@pytest.mark.parametrize("backend_name", ["eager", "aot_eager"])
def test_direct_add_shrink_expand_fallback_fullgraph_mark_dynamic_across_chunks(monkeypatch, backend_name: str) -> None:
    """Direct add_shrink/add_expand (as used by sharded _mcp_apply) must keep
    dynamic token counts symbolic across chunk boundaries under fullgraph compile."""
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType.A5,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
    ):
        wrapper = PunicaWrapperNPU(
            16,
            8,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=4,
                max_loras=2,
                fully_sharded_loras=True,
                lora_dtype=torch.bfloat16,
            ),
        )
    # 4 * 8 = 32 elems/token (shrink) and 6 * 4 = 24 elems/token (expand):
    # cap of 64 forces chunk_size=2 for both shrink and expand so 4 tokens = 2 chunks
    # and 5 tokens = 3 chunks.
    monkeypatch.setattr(wrapper, "_EXPAND_FALLBACK_MAX_WEIGHT_ELEMS", 64)

    hidden, rank = 8, 4
    output_slices = (6, 4)
    total_out = sum(output_slices)
    rng = torch.Generator().manual_seed(2026)
    lora_a = tuple(torch.randn((2, 1, rank, hidden), generator=rng, dtype=torch.bfloat16) * 0.25 for _ in output_slices)
    lora_b = tuple(torch.randn((2, 1, s, rank), generator=rng, dtype=torch.bfloat16) * 0.25 for s in output_slices)
    scale = 0.5

    compile_count = 0
    inner_backend = torch._dynamo.lookup_backend(backend_name)

    def _counting_backend(gm, example_inputs):
        nonlocal compile_count
        compile_count += 1
        return inner_backend(gm, example_inputs)

    def _sharded_apply(x: torch.Tensor, base_y: torch.Tensor) -> torch.Tensor:
        buf = torch.zeros((len(output_slices), x.shape[0], rank), dtype=torch.float32, device=x.device)
        wrapper.add_shrink(buf, x, lora_a, scale)
        y = base_y.clone()
        wrapper.add_expand(y, buf, lora_b, output_slices, add_inputs=True)
        return y

    torch._dynamo.reset()
    compiled_fn = torch.compile(_sharded_apply, backend=_counting_backend, fullgraph=True)

    # Run across chunk boundaries (4 tokens -> 2 chunks, 5 tokens -> 3 chunks, 3 tokens -> 2 chunks)
    # with is_prefill=True to mirror compiled prefill + dynamic token counts.
    cases = [
        ([1, 0, 2, 1], [0, -1, 1, 0]),
        ([2, 1, 0, 2, 1], [1, 0, -1, 1, 0]),
        ([0, 2, 1], [-1, 1, 0]),
    ]
    for index_mapping, expected_slots in cases:
        num_tokens = len(index_mapping)
        wrapper.update_metadata(
            LoRAMapping(index_mapping=index_mapping, prompt_mapping=index_mapping, is_prefill=True),
            [1, 2],
            max_loras=2,
            vocab_size=32,
        )
        x = torch.randn((num_tokens, hidden), generator=rng, dtype=torch.bfloat16) * 0.25
        base_y = torch.randn((num_tokens, total_out), generator=rng, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(base_y, 0)

        got = compiled_fn(x, base_y)
        expected = _sharded_apply(x, base_y)
        torch.testing.assert_close(got, expected, atol=0.0, rtol=0.0)
        for row, slot in enumerate(expected_slots):
            if slot < 0:
                assert torch.equal(got[row], base_y[row])

    assert compile_count == 1
    torch._dynamo.reset()
