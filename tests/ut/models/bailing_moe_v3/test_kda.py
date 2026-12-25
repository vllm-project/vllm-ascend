# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.bailing_moe_v3.kda import AscendBailingMoeV3KimiDeltaAttention
from vllm_ascend.ops.kimi_kda import AscendKDARuntime


@pytest.fixture
def layer():
    cls = AscendBailingMoeV3KimiDeltaAttention
    attention = cls.__new__(cls)
    nn.Module.__init__(attention)
    attention.head_dim = 2
    attention.local_num_heads = 2
    attention.projection_size_per_partition = 4
    attention.conv_size = 4
    attention.register_buffer("ascend_conv1d_weight", None, persistent=False)
    for i, name in enumerate(("q_conv1d", "k_conv1d", "v_conv1d")):
        conv = nn.Module()
        conv.weight = nn.Parameter(torch.arange(16, dtype=torch.float32).view(4, 1, 4) + i * 16)
        setattr(attention, name, conv)
    return attention


def test_convolution_pack_preserves_checkpoint_and_reload_storage(layer):
    layer.process_weights_after_loading(torch.bfloat16)
    packed = layer.ascend_conv1d_weight
    assert packed.is_contiguous()
    assert "ascend_conv1d_weight" not in layer.state_dict()
    torch.testing.assert_close(packed, torch.arange(48, dtype=torch.bfloat16).view(12, 4).t())
    with torch.no_grad():
        layer.v_conv1d.weight.fill_(7)
    layer.process_weights_after_loading(torch.bfloat16)
    assert layer.ascend_conv1d_weight is packed
    assert (packed[:, 8:] == 7).all()


@pytest.mark.parametrize("width", [1, 6])
def test_dspark_recurrent_graph_retains_the_previous_accepted_column(layer, width):
    # A verification may be followed by a single anchor at the length
    # boundary. Only the anchor needs to rebase the previous accepted state.
    requests = 4
    state = torch.empty(25, 2, 2, 2)
    table = torch.arange(1, 25, dtype=torch.int32).view(requests, 6)
    accepted = torch.tensor([6, 1, 3, 2], dtype=torch.int32)
    offsets = torch.arange(requests + 1, dtype=torch.int32) * width
    q = torch.empty(1, requests * width, 2, 2)
    plan = layer._ascend_kda_state_copy = Mock()
    with patch.object(AscendKDARuntime, "_run_recurrent", return_value=q) as kernel:
        output = layer._run_recurrent(q, q, q, q, q, state, offsets, table, num_accepted_tokens=accepted)
    assert output is q
    assert kernel.call_args.args[-1] is table
    if width == 1:
        assert plan.gather.call_args.args[1].tolist() == [6, PAD_SLOT_ID, 15, 20]
        assert plan.scatter.call_args.args[2].tolist() == [1, PAD_SLOT_ID, 13, 19]
        assert kernel.call_args.kwargs["num_accepted_tokens"].tolist() == [1] * requests
    else:
        plan.gather.assert_not_called()
        plan.scatter.assert_not_called()
        assert kernel.call_args.kwargs["num_accepted_tokens"] is accepted
    assert accepted.tolist() == [6, 1, 3, 2]


@pytest.mark.parametrize("separate", [False, True])
def test_gate_and_beta_reach_ascend_runtime_through_custom_op(layer, separate):
    layer.process_weights_after_loading(torch.bfloat16)
    layer.separate_b_proj = separate
    x = torch.arange(8, dtype=torch.bfloat16).view(2, 4)
    qkv = torch.cat((x, x + 10, x + 20), -1)
    beta = x[:, :2] - 1
    layer.qkv_proj = Mock(return_value=(qkv, None)) if separate else None
    layer.b_proj = Mock(return_value=(beta, None)) if separate else None
    layer.qkvb_proj = None if separate else Mock(return_value=(torch.cat((qkv, beta), -1), None))
    layer.f_proj = Mock(return_value=(x + 1, None))
    layer.g_proj = Mock(return_value=(x + 2, None))
    layer.o_proj = lambda tensor: (tensor, None)
    layer.o_norm = Mock()
    layer.prefix = "model.layers.0.self_attn"

    def run(mixed, gate, output_gate, processed_beta, core, *, beta_is_preprocessed):
        assert mixed.is_contiguous()
        torch.testing.assert_close(mixed, qkv)
        torch.testing.assert_close(gate, (x + 1).view(1, 2, 2, 2))
        assert output_gate is None
        assert beta_is_preprocessed
        torch.testing.assert_close(processed_beta, beta.float().sigmoid().unsqueeze(0))
        core.fill_(5)

    def custom_op(q, k, v, g1, beta, core, prefix):
        assert prefix == layer.prefix
        layer._forward(q_proj_states=q, k_proj_states=k, v_proj_states=v, g1=g1, beta=beta, core_attn_out=core)

    output = torch.zeros_like(x)
    with (
        patch("torch.ops.vllm.bailing_v3_kda_attention", side_effect=custom_op) as op,
        patch.object(AscendKDARuntime, "_forward", side_effect=run) as runtime,
    ):
        layer(x, torch.arange(2), output)
    op.assert_called_once()
    runtime.assert_called_once()
    layer.o_norm.forward_oot.assert_called_once()
    norm_call = layer.o_norm.forward_oot.call_args
    assert norm_call.args[0] is norm_call.kwargs["out"]
    torch.testing.assert_close(norm_call.args[1], (x + 2).view(2, 2, 2))
    assert (output == 5).all()


def test_only_requested_fp32_conv_rows_are_staged_and_null_slot_is_protected(layer):
    layer._conv_state_dim_first = True
    x = torch.ones(2, 12, dtype=torch.bfloat16)
    state = torch.ones(64, 12, 3, dtype=torch.float32)
    starts = torch.tensor([0, 1, 2], dtype=torch.int32)
    slots = torch.tensor([[3, 7], [NULL_BLOCK_ID, 8]], dtype=torch.int32)
    with (
        patch("vllm_ascend.models.bailing_moe_v3.kda.copy_conv_state") as copy_state,
        patch.object(AscendKDARuntime, "_run_causal_conv1d", return_value=x) as conv,
    ):
        layer._run_causal_conv1d(x, torch.empty(4, 12), state, starts, slots, None, run_mode=1)
    assert [call.kwargs["write_back"] for call in copy_state.call_args_list] == [False, True]
    assert copy_state.call_args.args[2].tolist() == [3, PAD_SLOT_ID]
    assert conv.call_args.kwargs["null_block_id"] == 2
    staged = conv.call_args.args[2]
    assert staged.shape == (3, 3, 12)
    assert staged.dtype == x.dtype


@pytest.fixture
def triton_chunk(monkeypatch):
    # Keep CPU tests independent of Triton compilation and NPU discovery.
    kernel = Mock()
    module = SimpleNamespace(chunk_kda_with_fused_gate=kernel)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.kda.kda", module)
    return kernel


@pytest.mark.parametrize(
    "host_cu,compact_cu,expected_cu",
    [
        ((0, 5), None, None),
        ((0, 4), None, (0, 4)),  # A trailing padding token must not advance the state.
        ((0, 2, 2, 5), (0, 2, 5), (0, 2, 5)),
    ],
)
def test_a3_bounded_prefill_uses_triton_with_live_states(layer, triton_chunk, host_cu, compact_cu, expected_cu):
    layer.gate_lower_bound = -4.0
    layer.A_log = torch.arange(2, dtype=torch.float32).view(1, 1, 2, 1)
    layer.dt_bias = torch.zeros(4)
    q, k, v = torch.arange(60, dtype=torch.bfloat16).view(1, 5, 3, 2, 2).unbind(2)
    gate, beta = torch.ones_like(q), torch.full(q.shape[:-1], 0.5)
    slots = torch.tensor([3, 1, 2][: len(host_cu) - 1], dtype=torch.int32)
    keep = torch.diff(torch.tensor(host_cu)) > 0
    live_slots = slots[keep]
    metadata = SimpleNamespace(
        cu_seqlens_host=host_cu,
        cu_seqlens_kern=compact_cu,
        keep_meta=keep if compact_cu is not None else None,
        chunk_indices_chunk64_host=(0, 0) if len(live_slots) == 1 else (0, 0, 1, 0),
    )
    state = torch.zeros(4, 2, 2, 2)
    initial = torch.ones_like(state[live_slots])
    layer._ascend_kda_state_copy = Mock()
    layer._ascend_kda_state_copy.gather.return_value = initial
    layer._kda_state_copy_ready = True
    output, final = torch.zeros_like(v), initial + 1
    triton_chunk.return_value = output, final

    with (
        patch("vllm_ascend.models.bailing_moe_v3.kda.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch.object(AscendKDARuntime, "_run_chunk_kda") as native,
    ):
        actual = layer._run_prefill(q, k, v, gate, beta, state, slots, keep, metadata)

    native.assert_not_called()
    triton_chunk.assert_called_once()
    args, kwargs = triton_chunk.call_args
    assert args[0] is q and args[1] is k
    torch.testing.assert_close(args[2], v)
    assert args[2].data_ptr() != v.data_ptr()  # The kernel overwrites its V input.
    assert args[3] is gate and args[4] is beta
    torch.testing.assert_close(args[5], layer.A_log.flatten())
    assert args[6] is layer.dt_bias
    assert kwargs["initial_state"] is initial
    assert kwargs["output_final_state"] and kwargs["use_qk_l2norm_in_kernel"]
    assert kwargs["safe_gate"] and kwargs["lower_bound"] == layer.gate_lower_bound
    if expected_cu is None:
        assert kwargs["cu_seqlens"] is None
    else:
        torch.testing.assert_close(kwargs["cu_seqlens"], torch.tensor(expected_cu, dtype=torch.int64))
    assert actual is output
    plan = layer._ascend_kda_state_copy
    torch.testing.assert_close(plan.gather.call_args.args[1], live_slots)
    torch.testing.assert_close(plan.gather.call_args.args[2], keep[keep])
    assert plan.scatter.call_args.args[0] is state and plan.scatter.call_args.args[1] is final
    torch.testing.assert_close(plan.scatter.call_args.args[2], live_slots)


@pytest.mark.parametrize("provider_available", [True, False])
def test_a3_prefill_selects_flash_kda_automatically(layer, triton_chunk, provider_available):
    q, k, v, gate = torch.zeros(4, 1, 5, 8, 128, dtype=torch.bfloat16).unbind(0)
    beta = torch.ones(1, 5, 8)
    state = torch.zeros(1, 8, 128, 128)
    a_log, bias = torch.zeros(8), torch.zeros(8, 128)
    flash_forward = Mock()

    with (
        patch("vllm_ascend.models.bailing_moe_v3.kda.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch(
            "vllm_ascend.models.bailing_moe_v3.flash_kda_prefill._load_provider",
            return_value=flash_forward if provider_available else None,
        ),
    ):
        result = layer._run_chunk_kda(q, k, v, gate, beta, state, (0, 5), (0, 0), a_log, bias, lower_bound=-5.0)

    if provider_available:
        flash_forward.assert_called_once()
        assert flash_forward.call_args.kwargs["beta_is_preprocessed"]
        assert result is flash_forward.return_value
        triton_chunk.assert_not_called()
    else:
        flash_forward.assert_not_called()
        triton_chunk.assert_called_once()
        assert result is triton_chunk.return_value


@pytest.mark.parametrize(
    "device,lower_bound",
    [(AscendDeviceType.A2, -5.0), (AscendDeviceType.A5, -5.0), (AscendDeviceType.A3, None)],
)
def test_chunk_kda_preserves_shared_runtime_fallback(layer, triton_chunk, device, lower_bound):
    q, k, v, gate = torch.zeros(4, 1, 5, 2, 2).unbind(0)
    beta, initial = torch.ones(1, 5, 2), torch.zeros(1, 2, 2, 2)
    args = (q, k, v, gate, beta, initial, (0, 5), (0, 0), torch.zeros(2), torch.zeros(4))
    with (
        patch("vllm_ascend.models.bailing_moe_v3.kda.get_ascend_device_type", return_value=device),
        patch.object(AscendKDARuntime, "_run_chunk_kda") as native,
    ):
        actual = layer._run_chunk_kda(*args, lower_bound=lower_bound)
    native.assert_called_once_with(*args, lower_bound=lower_bound)
    triton_chunk.assert_not_called()
    assert actual is native.return_value
