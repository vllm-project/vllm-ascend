# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import prefill_ops
from vllm_ascend.models.hy_v4_flash.attention_eager import EagerAttentionMixin


@pytest.mark.parametrize(("allow_wide_queries", "expected"), [(False, [4096, 4096]), (True, [8192])])
def test_window_launch_width_is_only_extended_for_eligible_prefill(monkeypatch, allow_wide_queries, expected):
    query = torch.empty(8192, 1, 1)
    launch_sizes = []

    def record_launch(q, cache, block_table, block_size, seq_len, sink, scale, window):
        launch_sizes.append(q.shape[0])
        return q

    monkeypatch.setattr(prefill_ops, "supports_banded_window", lambda *args: True)
    monkeypatch.setattr(prefill_ops, "_attend_c8_window_chunk", record_launch)
    result = prefill_ops.attend_c8_window(
        query, None, None, 64, 8704, None, 1.0, window=512, allow_wide_queries=allow_wide_queries
    )
    assert launch_sizes == expected
    assert result.shape == query.shape


def test_prefill_indexer_uses_precomputed_projections():
    queries = torch.empty(32, 1, 1, dtype=torch.bfloat16)
    indexer = SimpleNamespace(ratio=4, budget=512, encode_queries=Mock(return_value=(queries, None)))
    attention = EagerAttentionMixin()
    attention.indexer = indexer
    attention.fuse_c8_qk = True
    meta = SimpleNamespace(query_start_loc=[0, 32], seq_lens=[4096])
    projections = (torch.empty(32), torch.empty(32))
    output, _, uses_bf16 = attention._encode_eager_index_queries(
        meta,
        torch.empty(0, dtype=torch.uint8),
        queries,
        queries,
        torch.arange(32),
        queries,
        all_prefill=True,
        projected=projections,
    )
    assert output is queries
    assert uses_bf16
    assert indexer.encode_queries.call_args.kwargs["projected"] is projections
