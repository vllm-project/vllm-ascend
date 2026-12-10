# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import pytest
import torch

from tests.ut.attention import test_minimax_fa3 as fa3_helpers

fa3 = fa3_helpers.fa3


@pytest.mark.parametrize(("input_tokens", "expected_input_tokens"), [(8, 8), (0, 3)])
def test_tree_draft_fa3_metadata_retains_input_token_count(fa3, input_tokens, expected_input_tokens):
    namespace = fa3.AscendFlashAttentionMetadataBuilder.build.__globals__
    fa3_helpers.execute_nodes(
        fa3_helpers.ROOT / "vllm_ascend/attention/tree_attention/fa3_tree.py",
        {"AscendTreeDraftFA3AttentionMetadata", "AscendTreeDraftFA3AttentionMetadataBuilder"},
        namespace,
    )
    builder = object.__new__(namespace["AscendTreeDraftFA3AttentionMetadataBuilder"])
    builder.use_graph_buffers = False
    builder.scheduler_specs = ()
    offsets = torch.tensor([0, 3, 8], dtype=torch.int32)
    common = NS(
        num_reqs=2,
        num_actual_tokens=3,
        num_input_tokens=input_tokens,
        query_start_loc=offsets,
        query_start_loc_cpu=offsets,
        seq_lens=torch.tensor([8, 5], dtype=torch.int32),
        block_table_tensor=torch.tensor([[1], [0]], dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int32),
        max_query_len=3,
        causal=False,
    )

    metadata = builder.build(0, common)

    assert metadata.num_actual_tokens == 3
    assert metadata.num_input_tokens == expected_input_tokens
    assert metadata.num_decode_tokens == 0
    assert metadata.slot_mapping.tolist() == [0, 1, 2]
    assert metadata.query_start_loc.tolist() == [0, 3]
