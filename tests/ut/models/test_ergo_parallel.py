# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.models.ergo.parallel import group_fixed_ep_routes, pack_fixed_ep_routes, split_replicated_ep_input


@pytest.mark.parametrize("tokens", [1, 9, 18, 27, 36, 2048])
def test_ergo_ep_dispatches_each_tp_token_once(tokens):
    world_size = 8
    hidden = torch.arange(tokens, dtype=torch.float32).view(-1, 1)
    ids = torch.arange(8).expand(tokens, -1)
    weights = torch.full((tokens, 8), 0.125)
    shards = [split_replicated_ep_input(hidden, ids, weights, rank, world_size) for rank in range(world_size)]
    sizes = {shard[0].shape[0] for shard in shards}
    assert sizes == {(tokens + world_size - 1) // world_size}
    actual_hidden, actual_ids, actual_weights, valid = (torch.cat(group) for group in zip(*shards, strict=True))

    assert valid.sum().item() == tokens
    assert torch.equal(actual_hidden[valid], hidden)
    assert torch.equal(actual_ids[valid], ids.to(torch.int32))
    assert torch.equal(actual_weights[valid], weights)
    assert not actual_weights[~valid].any()


def test_ergo_fixed_ep_preserves_owner_and_group_sizes():
    hidden = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    ids = torch.tensor([[0, 3], [1, 2]])
    valid_tokens = torch.tensor([True, False])
    packed = pack_fixed_ep_routes(hidden, ids, valid_tokens, world_size=2, local_experts=2)

    rank_zero, rank_one = packed.chunk(2)
    for received, local_expert in ((rank_zero, 0), (rank_one, 1)):
        inputs, experts, counts, _, valid = group_fixed_ep_routes(received, 2)
        assert torch.equal(inputs[valid], hidden[:1])
        assert experts[valid].tolist() == [local_expert]
        assert counts.tolist() == ([1, 0] if local_expert == 0 else [0, 1])
