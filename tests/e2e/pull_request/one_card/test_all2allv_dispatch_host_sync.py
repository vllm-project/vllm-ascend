# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAll2AllV


def _make_dispatcher() -> TokenDispatcherWithAll2AllV:
    dispatcher = object.__new__(TokenDispatcherWithAll2AllV)
    dispatcher.top_k = 2
    dispatcher.num_experts = 4
    dispatcher.num_local_experts = 2
    dispatcher.lora_context = None
    dispatcher.local_expert_indices = [0, 1]
    dispatcher.expert_ids_per_ep_rank = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device="npu")
    dispatcher._input_splits_staging = None
    dispatcher._output_splits_staging = None
    dispatcher._splits_copy_done = None
    return dispatcher


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_all2allv_split_staging_reuses_pinned_buffers_across_zero_receive_dispatch():
    torch.npu.set_device(0)
    dispatcher = _make_dispatcher()
    hidden_states = torch.randn(4, 16, dtype=torch.bfloat16, device="npu")

    normal_global_counts = torch.tensor([[2, 2, 2, 2], [1, 1, 3, 3]], dtype=torch.int64, device="npu")
    zero_global_counts = torch.tensor([[0, 0, 4, 4], [0, 0, 4, 4]], dtype=torch.int64, device="npu")

    def dispatch(topk_ids):
        return dispatcher.token_dispatch(
            MoETokenDispatchInput(
                hidden_states=hidden_states,
                topk_weights=torch.ones_like(topk_ids, dtype=torch.float32),
                topk_ids=topk_ids,
                routing=MoeRouterInput(
                    expert_map=None, global_redundant_expert_num=0, mc2_mask=None, apply_router_weight_on_input=False
                ),
                quant=MoEQuantParams(),
            )
        )

    def fake_permute(tokens, indices, num_out_tokens=None):
        if num_out_tokens is None:
            # The receive-side permutation must get one local expert index per token.
            assert indices.numel() == tokens.size(0)
            return tokens, indices
        # Dispatch releases the send buffer, so it cannot alias hidden_states.
        return tokens.new_empty((num_out_tokens, tokens.size(1))), indices.flatten()

    def fake_all_to_all(tokens, output_splits, input_splits, group):
        assert tokens.size(0) == sum(input_splits)
        return None, tokens.new_empty((sum(output_splits), tokens.size(1))), MagicMock()

    with (
        patch.object(
            TokenDispatcherWithAll2AllV,
            "ep_group",
            new_callable=PropertyMock,
            return_value=object(),
        ),
        patch.object(
            TokenDispatcherWithAll2AllV,
            "ep_size",
            new_callable=PropertyMock,
            return_value=2,
        ),
        patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.gather_from_sequence_parallel_region",
            side_effect=[normal_global_counts, zero_global_counts],
        ),
        patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.torch.histc",
            side_effect=[normal_global_counts[0], zero_global_counts[0]],
        ),
        patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.torch_npu.npu_moe_token_permute",
            side_effect=fake_permute,
        ),
        patch("vllm_ascend.ops.fused_moe.token_dispatcher.async_all_to_all", side_effect=fake_all_to_all),
    ):
        first = dispatch(torch.tensor([[0, 2], [1, 3]] * 2, device="npu"))
        input_staging = dispatcher._input_splits_staging
        output_staging = dispatcher._output_splits_staging
        split_event = dispatcher._splits_copy_done

        second = dispatch(torch.tensor([[2, 3]] * 4, device="npu"))

    assert input_staging is not None and input_staging.is_pinned()
    assert output_staging is not None and output_staging.is_pinned()
    assert dispatcher._input_splits_staging is input_staging
    assert dispatcher._output_splits_staging is output_staging
    assert dispatcher._splits_copy_done is split_event

    assert first.combine_metadata.input_splits == [4, 4]
    assert first.combine_metadata.output_splits == [4, 2]
    assert first.hidden_states.size(0) == 6
    assert second.combine_metadata.input_splits == [0, 8]
    assert second.combine_metadata.output_splits == [0, 0]
    assert second.hidden_states.size(0) == 0
