# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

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


@pytest.mark.parametrize(
    "use_ep, memory, eager, adaptive, k, graph_tokens, expected",
    [
        (True, 0.95, False, False, 8, 36, 9),
        (True, 0.95, False, False, 8, 0, 0),
        (True, 0.92, False, False, 8, 36, 0),
        (False, 0.95, False, False, 8, 36, 0),
        (True, 0.95, True, False, 8, 36, 0),
        (True, 0.95, False, True, 8, 36, 0),
        (True, 0.95, False, False, 12, 36, 0),
    ],
)
def test_ergo_mc2_decode_token_limit(use_ep, memory, eager, adaptive, k, graph_tokens, expected):
    from vllm.config import CUDAGraphMode

    from vllm_ascend.models.ergo.model import mc2_decode_token_limit

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=use_ep, tensor_parallel_size=8),
        model_config=SimpleNamespace(enforce_eager=eager),
        cache_config=SimpleNamespace(gpu_memory_utilization=memory),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, max_cudagraph_capture_size=graph_tokens
        ),
        speculative_config=SimpleNamespace(
            method="dspark", num_speculative_tokens=k, enable_adaptive_verification=adaptive
        ),
    )
    assert mc2_decode_token_limit(config) == expected
