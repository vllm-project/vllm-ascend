# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit coverage for the pool-key-indexer compact layout plumbing."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from vllm_ascend.ops import cann_keypool
from vllm_ascend.ops.triton import glm5_next_cann_keypool as adapters


def _op_with_schema(*argument_names: str) -> SimpleNamespace:
    return SimpleNamespace(
        default=SimpleNamespace(
            _schema=SimpleNamespace(arguments=[SimpleNamespace(name=name) for name in argument_names])
        )
    )


def test_sparse_indices_mode_detection():
    assert cann_keypool.pool_key_indexer_supports_sparse_indices_mode(
        _op_with_schema("query", "pool_key", "sparse_indices_mode")
    )
    assert not cann_keypool.pool_key_indexer_supports_sparse_indices_mode(_op_with_schema("query", "pool_key"))
    assert not cann_keypool.pool_key_indexer_supports_sparse_indices_mode(object())


def _adapter_inputs():
    query = torch.empty(2, 1, 4)
    weights = torch.empty(2, 1)
    padded_query = torch.empty(3, 1, 4)
    padded_weights = torch.empty(3, 1)
    query_ends = torch.tensor([1, 2, 3], dtype=torch.int32)
    key_lengths = torch.tensor([8, 8, 1], dtype=torch.int32)
    tails = torch.empty(3, 4, dtype=torch.int64)
    tables = torch.empty(3, 1, dtype=torch.int32)
    return query, weights, (padded_query, padded_weights, query_ends, key_lengths, tails, tables)


def test_pool_key_indexer_nonempty_forwards_sparse_indices_mode(monkeypatch):
    query, weights, padded = _adapter_inputs()
    monkeypatch.setattr(cann_keypool, "prepare_nonempty_keypool_inputs", lambda *args, **kwargs: padded)
    indices = torch.empty(3, 8, dtype=torch.int32)
    values = torch.empty(3, 8, dtype=torch.float32)
    op = MagicMock(return_value=(indices, values))

    output, returned_values = cann_keypool.pool_key_indexer_nonempty(
        op,
        query,
        "pool_key",
        weights,
        "pool_tail_k",
        actual_seq_q=torch.empty(2, dtype=torch.int32),
        actual_seq_k=torch.empty(2, dtype=torch.int32),
        block_table=torch.empty(2, 1, dtype=torch.int32),
        topk=8,
        pool_size=4,
        sparse_indices_mode=1,
    )

    assert op.call_args.kwargs["sparse_indices_mode"] == 1
    assert output.data_ptr() == indices.data_ptr()
    assert output.shape == (2, 8)
    assert returned_values is values


def test_pool_key_indexer_nonempty_omits_mode_without_support(monkeypatch):
    query, weights, padded = _adapter_inputs()
    monkeypatch.setattr(cann_keypool, "prepare_nonempty_keypool_inputs", lambda *args, **kwargs: padded)
    op = MagicMock(return_value=(torch.empty(3, 8, dtype=torch.int32), torch.empty(3, 8)))

    cann_keypool.pool_key_indexer_nonempty(
        op,
        query,
        "pool_key",
        weights,
        "pool_tail_k",
        actual_seq_q=torch.empty(2, dtype=torch.int32),
        actual_seq_k=torch.empty(2, dtype=torch.int32),
        block_table=torch.empty(2, 1, dtype=torch.int32),
        topk=8,
        pool_size=4,
    )

    assert "sparse_indices_mode" not in op.call_args.kwargs


def test_descale_fixup_launches_a_single_kernel(monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr(adapters, "_descale_fixup_kernel", launch)
    value = torch.zeros(3, 5)

    result = adapters.descale_fixup(value)

    assert result.shape == value.shape
    assert result.data_ptr() != value.data_ptr()
    assert launch.__getitem__.call_args.args == ((1,),)
    call = launch.__getitem__.return_value.call_args
    assert call.args[0] is value
    assert call.args[1] is result
    assert call.args[2] == 15
    assert call.kwargs["BLOCK"] == 1024


def test_descale_fixup_handles_empty_input(monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr(adapters, "_descale_fixup_kernel", launch)

    result = adapters.descale_fixup(torch.empty(0))

    assert result.numel() == 0
    launch.__getitem__.assert_not_called()
