# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
from vllm_ascend.ops.fused_moe.token_dispatcher import (
    EXPERT_TOKEN_NUMS_TYPE_COUNT,
    EXPERT_TOKEN_NUMS_TYPE_KEY_VALUE,
    TokenDispatcherWithAllGather,
)
from vllm_ascend.quantization.quant_type import QuantType


def test_bf16_allgather_key_value_groups_graph_replay():
    if not get_current_hardware_profile().supports(HardwareCapability.BF16_MOE_KEY_VALUE_GROUPS):
        pytest.skip("Requires BF16 key-value MoE support")

    num_experts, tokens, top_k = 128, 4, 8
    dispatcher = TokenDispatcherWithAllGather(top_k=top_k, num_experts=num_experts, num_local_experts=num_experts)
    hidden = torch.randn(tokens, 128, dtype=torch.bfloat16, device="npu")
    scores = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.bfloat16, device="npu")
    routed_ids = torch.arange(tokens * top_k, dtype=torch.int32, device="npu").view(tokens, top_k)
    # Use ND weights here. Separate A3 runs verified NZ in eager mode and ACL Graph replay.
    gate_up = torch.randn(num_experts, 128, 128, dtype=torch.bfloat16, device="npu")
    down = torch.randn(num_experts, 64, 128, dtype=torch.bfloat16, device="npu")

    def forward(allow_key_value_groups):
        fused_input = build_fused_experts_input(
            hidden_states=hidden,
            topk_weights=scores,
            topk_ids=routed_ids,
            quant_type=QuantType.NONE,
            allow_key_value_groups=allow_key_value_groups,
        )
        routed = dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=fused_input))
        assert routed.group_list_type == (
            EXPERT_TOKEN_NUMS_TYPE_KEY_VALUE if allow_key_value_groups else EXPERT_TOKEN_NUMS_TYPE_COUNT
        )
        gmm_args = dict(
            split_item=2, group_type=0, group_list_type=routed.group_list_type, group_list=routed.group_list
        )
        gate_up_out = torch_npu.npu_grouped_matmul([routed.hidden_states], [gate_up], **gmm_args)[0]
        activated = torch_npu.npu_swiglu(gate_up_out)
        down_out = torch_npu.npu_grouped_matmul([activated], [down], **gmm_args)[0]
        return dispatcher.token_combine(down_out, routed.combine_metadata)

    torch.testing.assert_close(forward(True), forward(False), rtol=0, atol=0)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = forward(True)
    # Replace 32 active experts with the same eight high-numbered experts
    # on every row, so stale entries from capture would affect the result.
    routed_ids.copy_(torch.arange(120, 128, dtype=torch.int32, device="npu").expand_as(routed_ids))
    graph.replay()
    torch.testing.assert_close(actual, forward(False), rtol=0, atol=0)
