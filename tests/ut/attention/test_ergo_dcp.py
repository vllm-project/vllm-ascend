# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.context_parallel.ergo_dcp import AscendErgoDCPImpl


@pytest.mark.parametrize("interleave", [1, 2])
@pytest.mark.parametrize("query_len", [1, 11])
def test_ergo_dcp_sharded_attention_matches_causal_attention(interleave, query_len):
    seq_len = 11
    rng = torch.Generator().manual_seed(19)
    query = torch.randn(query_len, 4, 3, generator=rng)
    keys = torch.randn(seq_len, 3, generator=rng)
    values = torch.randn(seq_len, 3, generator=rng)
    positions = torch.arange(seq_len)
    block_size = 4
    block_table = torch.tensor([2, 0])
    scale = query.shape[-1] ** -0.5

    partials, lses = [], []
    for rank in range(2):
        local_positions = positions[positions // interleave % 2 == rank]
        local = torch.arange(local_positions.numel())
        blocks, offsets = block_table[local // block_size], local % block_size
        key_cache = torch.zeros(3, block_size, 1, 3)
        value_cache = torch.zeros_like(key_cache)
        key_cache[blocks, offsets, 0] = keys[local_positions]
        value_cache[blocks, offsets, 0] = values[local_positions]
        impl = SimpleNamespace(
            num_kv_heads=1,
            dcp_size=2,
            dcp_rank=rank,
            scale=scale,
            _kv_tile_size=2,
            key_cache=key_cache,
            value_cache=value_cache,
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave)),
        )
        out, lse = AscendErgoDCPImpl._sequence_attention(impl, query, block_table, seq_len)
        partials.append(out)
        lses.append(lse)

    actual = (torch.stack(partials) * torch.stack(lses).softmax(dim=0).unsqueeze(-1)).sum(dim=0)
    query_positions = torch.arange(seq_len - query_len, seq_len)
    scores = torch.einsum("qhd,sd->qhs", query, keys) * scale
    scores.masked_fill_(positions > query_positions[:, None, None], -torch.inf)
    expected = torch.einsum("qhs,sd->qhd", scores.softmax(dim=-1), values)

    torch.testing.assert_close(actual, expected)
