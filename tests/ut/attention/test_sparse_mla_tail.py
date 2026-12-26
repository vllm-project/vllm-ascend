# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression: ``sparse_mla`` must zero the padded query tail.

The mask must come from ``num_actual_tokens`` (``smla_valid_mask``), not from
``query_start_loc[-1]``: under FULL-graph replay ``query_start_loc`` is padded
up to the capture size, so ``query_start_loc[-1] == query.shape[0]`` and a
mask keyed on it would be a no-op.
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.attention import sfa_v1


def _metadata(capacity, actual):
    valid = torch.zeros(capacity, 1, dtype=torch.bool)
    valid[:actual] = True
    return SimpleNamespace(
        block_size=128,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        seq_lens=torch.tensor([actual], dtype=torch.int32),
        # FULL-graph replay: the terminator is padded up to the capacity.
        query_start_loc=torch.tensor([0, capacity], dtype=torch.int32),
        num_actual_tokens=actual,
        smla_metadata=None,
        dcp_context=None,
        smla_valid_mask=valid,
    )


def _run(fake_op, capacity, actual, return_lse):
    ops = SimpleNamespace(npu_sparse_flash_attention=fake_op)
    metadata = _metadata(capacity, actual)
    query = torch.ones(capacity, 1, 4)
    cache = torch.ones(1, 1, 1, 4)
    indices = torch.zeros(capacity, 1, 4, dtype=torch.int32)
    with (
        patch.object(torch.ops, "_C_ascend", ops, create=True),
        patch.object(sfa_v1, "_view_cache_as_operator_pages", lambda cache, block_size: cache),
    ):
        return sfa_v1.sparse_mla(query, cache, indices, metadata, 1.0, return_lse=return_lse)


def test_sparse_mla_zeros_padded_tail_full_graph():
    capacity, actual, heads = 8, 5, 2

    def fake_op(**kwargs):
        query = kwargs["query"]
        out = torch.full((query.shape[0], heads, query.shape[-1]), float("nan"))
        out[:actual] = 1.0
        # The real operator always returns a 3-tuple; lse/sum are empty when
        # ``return_softmax_lse`` is off.
        return (out, None, None)

    out = _run(fake_op, capacity, actual, return_lse=False)

    assert torch.isfinite(out[actual:]).all()
    assert (out[actual:] == 0).all()
    assert (out[:actual] == 1.0).all()


def test_sparse_mla_zeros_padded_tail_return_lse():
    capacity, actual, heads = 8, 5, 2

    def fake_op(**kwargs):
        query = kwargs["query"]
        out = torch.full((query.shape[0], heads, query.shape[-1]), float("nan"))
        out[:actual] = 1.0
        softmax_lse = torch.zeros(1, query.shape[0], 1)
        softmax_sum = torch.ones(1, query.shape[0], 1)
        return (out, softmax_lse, softmax_sum)

    out, _lse = _run(fake_op, capacity, actual, return_lse=True)

    assert torch.isfinite(out[actual:]).all()
    assert (out[actual:] == 0).all()
    assert (out[:actual] == 1.0).all()
