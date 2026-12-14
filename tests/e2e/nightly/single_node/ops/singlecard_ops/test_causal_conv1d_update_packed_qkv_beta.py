# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import causal_conv1d_update

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.utils import AscendDeviceType, enable_custom_op

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3,
    reason="Requires Ascend A3",
)


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize("strided_state", [False, True])
def test_packed_kda_conv_matches_restore_then_conv(tp, width, use_graph, strided_state):
    assert enable_custom_op(), "Failed to load vLLM Ascend custom operators"
    packed_conv = torch.ops._C_ascend.causal_conv1d_update_packed_qkv_beta
    # A single request uses 48 tiles. Multiple requests share up to 48 AIVs.
    capacity = width if strided_state else 2 * width
    rank_heads = 96 // tp
    rank_width = rank_heads * 128
    rank_qkv = 3 * rank_width
    channels = tp * rank_qkv
    dtype = torch.bfloat16
    torch.manual_seed(1234)
    received = torch.randn((tp, capacity, rank_qkv + rank_heads), device="npu", dtype=dtype) * 0.25
    weight = torch.randn((4, channels), device="npu", dtype=dtype) * 0.25
    initial_state = torch.randn((6, width + 2, channels), device="npu", dtype=dtype) * 0.25
    if strided_state:
        state_storage = torch.full((6, width + 2, channels + 16), -1, device="npu", dtype=dtype)
        state = state_storage[..., :channels]
        state.copy_(initial_state)
        offsets, block_ids, acceptance = [0, width], [1], [2]
        index_dtype, accepted_dtype = torch.int64, torch.int32
    else:
        state = initial_state.clone()
        offsets, block_ids, acceptance = [0, width, capacity - 1, capacity], [1, 3, 0], [2, 1, 1]
        index_dtype, accepted_dtype = torch.int32, torch.int64

    starts = torch.tensor(offsets, device="npu", dtype=index_dtype)
    # Use a nonzero storage offset and the column stride of RecoverSSM metadata.
    index_table = torch.tensor([[5, block_id] for block_id in block_ids], device="npu", dtype=index_dtype)
    indices = index_table[:, 1]
    accepted = torch.tensor(acceptance, device="npu", dtype=accepted_dtype)

    if use_graph:
        packed_conv(received, state, weight, starts, indices, accepted, width)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output, beta = packed_conv(received, state, weight, starts, indices, accepted, width)

    def check(offsets, block_ids, acceptance):
        tokens = offsets[-1]
        # The trailing null block restores beta but has no defined Conv1d output.
        conv_tokens = offsets[-2] if block_ids[-1] == 0 else tokens
        starts.copy_(torch.tensor(offsets, dtype=starts.dtype))
        indices.copy_(torch.tensor(block_ids, dtype=indices.dtype))
        accepted.copy_(torch.tensor(acceptance, dtype=accepted.dtype))
        state.copy_(initial_state)
        reference_state = initial_state.clone()

        qkv_ref = (
            received[..., :rank_qkv].view(tp, capacity, 3, rank_width).permute(1, 2, 0, 3).reshape(capacity, channels)
        )
        beta_ref = received[..., rank_qkv:].permute(1, 0, 2).reshape(1, capacity, 96)
        reference = causal_conv1d_update(
            qkv_ref[:tokens],
            reference_state,
            weight,
            bias=None,
            activation="silu",
            conv_state_indices=indices.to(torch.int32).contiguous(),
            num_accepted_tokens=accepted.to(torch.int32),
            query_start_loc=starts.to(torch.int32),
            max_query_len=width,
            null_block_id=0,
            out=torch.empty_like(qkv_ref[:tokens]),
        )
        if use_graph:
            graph.replay()
            actual, beta_actual = output, beta
        else:
            actual, beta_actual = packed_conv(received, state, weight, starts, indices, accepted, width)
        torch.testing.assert_close(actual[:conv_tokens], reference[:conv_tokens], rtol=0.02, atol=0.02)
        torch.testing.assert_close(state, reference_state, rtol=0, atol=0)
        torch.testing.assert_close(beta_actual[:, :tokens], beta_ref[:, :tokens], rtol=0, atol=0)
        if strided_state:
            padding = state_storage[..., channels:]
            torch.testing.assert_close(padding, torch.full_like(padding, -1), rtol=0, atol=0)

    check(offsets, block_ids, acceptance)
    if use_graph:
        if strided_state:
            check([0, width - 1], [2], [1])
        else:
            check([0, width - 1, capacity - 2, capacity - 2], [2, 4, 0], [1, 2, 1])
