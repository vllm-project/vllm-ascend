# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.ut.ops.test_gdn_attn_builder import (
    BatchSpec,
    _make_builder,
    _patch_missing_runtime_cdiv,
    create_common_attn_metadata,
)
from vllm_ascend.attention import gdn_attn_builder
from vllm_ascend.ops import recurrent_pcp
from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBuilder
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("for_capture", [False, True])
def test_real_builder_pcp8_context_restores_and_scatters(rank, for_capture, monkeypatch):
    _patch_missing_runtime_cdiv(monkeypatch)
    group = SimpleNamespace(rank_in_group=rank, world_size=8)

    def make_kimi(spec, layers, config, device):
        config.parallel_config.prefill_context_parallel_size = 8
        config.parallel_config.pcp_shard_decode_requests = True
        return KimiKDAHostMetadataBuilder(spec, layers, config, device)

    with (
        patch.object(recurrent_pcp, "get_pcp_group", return_value=group),
        patch.object(gdn_attn_builder, "get_pcp_group", return_value=group),
    ):
        builder = _make_builder(
            device=torch.device("cpu"), num_heads=32, num_speculative_tokens=0, builder_cls=make_kimi
        )
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[15], query_lens=[15]), block_size=16, device=torch.device("cpu")
        )
        # Rank-major all-gather of cyclic shards must restore causal order.
        restore = torch.tensor([2 * (i % 8) + i // 8 for i in range(15)])
        layout = torch.tensor([token if token < 15 else 0 for r in range(8) for token in (r, r + 8)])
        context = AscendPCPAttentionContext(
            local_num_tokens=2,
            global_batch=SimpleNamespace(num_tokens=15, has_prefill=True),
            global_block_tables=(),
            global_slot_mappings=torch.empty(0),
            hidden_restore_idx=restore,
            padded_gather_idx=layout,
            local_token_indices=torch.arange(rank, 15, 8),
        )
        common.pcp_context = context
        if for_capture:
            metadata = builder.build_for_cudagraph_capture(common)
        else:
            metadata = builder.build(common_prefix_len=0, common_attn_metadata=common)

    gathered = torch.tensor([[r, r + 8 if r < 7 else -1] for r in range(8)]).float().reshape(-1, 1)
    group.all_gather = lambda x, dim: gathered

    def project(hidden, positions):
        torch.testing.assert_close(hidden[:15, 0], torch.arange(15).float())
        assert hidden[15, 0] == 0
        return (hidden[metadata.pcp_output_indices] * 10 + 1).chunk(8)[rank]

    forward = SimpleNamespace(
        attn_metadata={"kda": metadata}, no_compile_layers={"kda": SimpleNamespace(_forward_projections=project)}
    )
    with (
        patch.object(recurrent_pcp, "get_pcp_group", return_value=group),
        patch.object(recurrent_pcp, "get_forward_context", return_value=forward),
    ):
        local = gathered[2 * rank : 2 * rank + 2]
        output = torch.empty_like(local)
        recurrent_pcp.recurrent_pcp_forward_with_output(local, output, "kda")
    expected = layout.chunk(8)[rank].float() * 10 + 1
    if rank == 7:
        expected[1] = 0
    torch.testing.assert_close(output[:, 0], expected)
