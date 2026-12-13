# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operator-level tests for the PIVOT indexer selection operators.

Calls exactly the two entry points that ``vllm_ascend/attention/pivot_indexer.py``
uses:

- ``torch.ops._C_ascend.npu_indexer_coarse_screen``: ranks the historical
  prefix of every coarse row and returns ``coarse_count`` KV positions plus the
  ``aslk`` entry count per row;
- ``torch.ops._C_ascend.npu_indexer_refine``: re-scores those candidates per
  query and returns ``sparse_count`` KV positions.

Reference semantics (``csrc/attention/pivot_coarse_select/README.md``): the
grouped route reserves up to ``2 * group_size - 1`` positions for the local
window around each group's final query and ranks the historical prefix by the
weighted head sum ``sum_h(weights[t, h] * dot(query[t, h], key[pos]))``. Reuse
mode with ``is_modify_localwindow=True`` emits one row per raw token and
replaces the tail of the group row with the keys that become visible to each
token. Unused positions carry ``-1``. ``aslk`` reports the number of valid
entries of each row: for grouped refine rows that is the retained history plus
the group's newly visible window keys, and for reuse rows it is the keys
visible to that raw token, capped at the budget.

Every case uses an identity page table, so KV positions coincide with physical
token slots, and every batch is short enough that the documented geometry alone
determines the expected selection. That keeps the checks independent of the
emission order and of the scoring tie-break. Coverage: grouped refine and
reuse rows, FP16 and BF16 activations, FP32 and activation-dtype weights, the
``-1`` padding contract, the ``aslk`` validity contract, determinism, and the
argument validation of both schemas. The tensors use binary fractions so the
expected arithmetic stays exact in every supported dtype.
"""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env(include_vendor_lib=True)
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped] # noqa: E402,F401

enable_custom_op()

HEAD_DIM = 128
NUM_HEADS = 32
PAGE_SIZE = 128
COARSE_COUNT = 4096
REUSE_COUNT = 2048
REFINE_COUNT = 2048


def require_pivot_ops():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("PIVOT indexer operators run on Ascend 910B and 910C only")
    for name in ("npu_indexer_coarse_screen", "npu_indexer_refine"):
        if not hasattr(torch.ops, "_C_ascend") or not hasattr(torch.ops._C_ascend, name):
            pytest.skip(f"requires the {name} custom operator")


def make_qkv(query_lengths, key_lengths, *, dtype, weights_dtype=torch.float32):
    """Token-major query and weights plus a paged key with an identity page map."""
    generator = torch.Generator().manual_seed(17)
    tokens = sum(query_lengths)
    pages = (max(key_lengths) + PAGE_SIZE - 1) // PAGE_SIZE
    # Quarters and eighths are exact in BF16, FP16 and FP32.
    query = (torch.randint(-2, 3, (tokens, NUM_HEADS, HEAD_DIM), generator=generator).float() / 4).to(dtype)
    weights = torch.randint(-4, 5, (tokens, NUM_HEADS), generator=generator).float() / 8
    weights = weights.to(weights_dtype)
    key = (torch.randint(-2, 3, (pages * PAGE_SIZE, 1, HEAD_DIM), generator=generator).float() / 4).to(dtype)
    key = key.view(pages, PAGE_SIZE, 1, HEAD_DIM)
    table = torch.arange(pages, dtype=torch.int32).view(1, -1).expand(len(query_lengths), -1).contiguous()
    return {
        "query": query,
        "weights": weights,
        "key": key,
        "block_table": table,
        "query_ends": torch.tensor(query_lengths, dtype=torch.int32).cumsum(0).to(torch.int32),
        "key_lengths": torch.tensor(key_lengths, dtype=torch.int32),
    }


def valid_ids(row, budget):
    """Selected positions of one output row, with the -1 padding removed."""
    flat = row.tolist()
    assert len(flat) == budget
    ids = [item for item in flat if item >= 0]
    assert len(ids) == len(set(ids)), f"positions must be unique, got {ids}"
    return ids


def run_coarse_screen(inputs, *, group_size, coarse_count, reuse=False):
    candidates, aslk = torch.ops._C_ascend.npu_indexer_coarse_screen(
        inputs["query"].npu(),
        inputs["weights"].npu(),
        inputs["key"].npu(),
        actual_seq_lengths_query=inputs["query_ends"].npu(),
        actual_seq_lengths_key=inputs["key_lengths"].npu(),
        block_table=inputs["block_table"].npu(),
        coarse_count=coarse_count,
        has_window=1,
        group_size=group_size,
        proxy_mode=1,
        is_modify_localwindow=reuse,
    )
    torch.npu.synchronize()
    return candidates, aslk


def run_refine(inputs, candidates, aslk, *, window_size=2, sparse_count=REFINE_COUNT):
    refined = torch.ops._C_ascend.npu_indexer_refine(
        inputs["query"].npu(),
        inputs["key"].npu(),
        inputs["weights"].npu(),
        candidates.npu(),
        sequence_lengths=inputs["key_lengths"].npu(),
        actual_seq_lengths_query=inputs["query_ends"].npu(),
        actual_seq_lengths_key=aslk.npu(),
        block_table=inputs["block_table"].npu(),
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=sparse_count,
        window_size=window_size,
    )
    torch.npu.synchronize()
    return refined


def test_coarse_screen_historyless_group_selects_only_its_window():
    """A group whose queries are its own history has an empty prefix, so the
    only candidates are the two group keys and ``aslk`` counts them."""
    require_pivot_ops()
    inputs = make_qkv([2], [2], dtype=torch.bfloat16)
    candidates, aslk = run_coarse_screen(inputs, group_size=2, coarse_count=COARSE_COUNT)
    assert candidates.shape == (1, COARSE_COUNT)
    assert candidates.dtype == torch.int32
    assert aslk.shape == (1,) and aslk.dtype == torch.int32
    assert aslk.tolist() == [2]
    assert sorted(valid_ids(candidates[0], COARSE_COUNT)) == [0, 1]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_coarse_screen_grouped_selects_window_and_short_prefix(dtype):
    """With four historical keys the prefix fits the budget, so the candidate
    row is exactly the visible range {0..5} and ``aslk`` counts history plus
    the two group keys."""
    require_pivot_ops()
    inputs = make_qkv([2], [6], dtype=dtype)
    candidates, aslk = run_coarse_screen(inputs, group_size=2, coarse_count=COARSE_COUNT)
    assert aslk.tolist() == [6]
    assert sorted(valid_ids(candidates[0], COARSE_COUNT)) == [0, 1, 2, 3, 4, 5]


def test_coarse_screen_reuse_emits_one_row_per_token():
    """Reuse with local-window updates returns one 2048-wide row per raw token;
    ``aslk`` counts the keys each raw token has seen and the final token sees
    every key the group can see."""
    require_pivot_ops()
    inputs = make_qkv([4], [4], dtype=torch.bfloat16)
    candidates, aslk = run_coarse_screen(inputs, group_size=4, coarse_count=REUSE_COUNT, reuse=True)
    assert candidates.shape == (4, REUSE_COUNT)
    assert aslk.shape == (4,)
    assert aslk.tolist() == [1, 2, 3, 4]
    for row in range(4):
        ids = valid_ids(candidates[row], REUSE_COUNT)
        assert all(0 <= item < 4 for item in ids), f"row {row} leaked a position: {ids}"
    assert sorted(valid_ids(candidates[3], REUSE_COUNT)) == [0, 1, 2, 3]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weights_dtype", [torch.float32, None])
def test_refine_rescores_coarse_candidates(dtype, weights_dtype):
    """Refine emits one sparse row per query. Below the budget every shared
    candidate and the query's new window keys survive, and the causal mask
    drops positions after each query: the first query sees {0..4} and the
    second sees {0..5}."""
    require_pivot_ops()
    weights_dtype = dtype if weights_dtype is None else weights_dtype
    inputs = make_qkv([2], [6], dtype=dtype, weights_dtype=weights_dtype)
    candidates, aslk = run_coarse_screen(inputs, group_size=2, coarse_count=COARSE_COUNT)
    refined = run_refine(inputs, candidates, aslk)
    assert refined.shape == (2, 1, REFINE_COUNT)
    assert refined.dtype == torch.int32
    history = 4
    for token in range(2):
        ids = valid_ids(refined[token, 0], REFINE_COUNT)
        expected = list(range(history + token + 1))
        assert sorted(ids) == expected, f"token {token}: expected {expected}, got {sorted(ids)}"


def test_refine_is_deterministic():
    """Repeating a call on identical inputs returns identical positions."""
    require_pivot_ops()
    inputs = make_qkv([1], [3], dtype=torch.bfloat16)
    candidates, aslk = run_coarse_screen(inputs, group_size=2, coarse_count=COARSE_COUNT)
    first = run_refine(inputs, candidates, aslk, window_size=2, sparse_count=64)
    second = run_refine(inputs, candidates, aslk, window_size=2, sparse_count=64)
    assert first.shape == (1, 1, 64)
    assert sorted(valid_ids(first[0, 0], 64)) == [0, 1, 2]
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_coarse_screen_argument_validation():
    """The coarse schema rejects out-of-contract arguments before dispatch."""
    require_pivot_ops()
    inputs = make_qkv([2], [6], dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="coarse_count must be 2048 or 4096"):
        run_coarse_screen(inputs, group_size=2, coarse_count=1000)
    with pytest.raises(RuntimeError, match="group_size must be between 1 and 16"):
        run_coarse_screen(inputs, group_size=17, coarse_count=COARSE_COUNT)
    with pytest.raises(RuntimeError, match="has_window must be 1"):
        torch.ops._C_ascend.npu_indexer_coarse_screen(
            inputs["query"].npu(),
            inputs["weights"].npu(),
            inputs["key"].npu(),
            actual_seq_lengths_query=inputs["query_ends"].npu(),
            actual_seq_lengths_key=inputs["key_lengths"].npu(),
            block_table=inputs["block_table"].npu(),
            coarse_count=COARSE_COUNT,
            has_window=0,
            group_size=2,
            proxy_mode=1,
            is_modify_localwindow=False,
        )


def test_refine_argument_validation():
    """Refine rejects unsupported window sizes and non-TND query layouts."""
    require_pivot_ops()
    inputs = make_qkv([2], [6], dtype=torch.bfloat16)
    candidates = torch.full((1, COARSE_COUNT), -1, dtype=torch.int32, device="npu")
    aslk = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="window_size must be in"):
        run_refine(inputs, candidates, aslk, window_size=17)
    with pytest.raises(RuntimeError, match="layout_query only supported TND"):
        torch.ops._C_ascend.npu_indexer_refine(
            inputs["query"].npu(),
            inputs["key"].npu(),
            inputs["weights"].npu(),
            candidates,
            sequence_lengths=inputs["key_lengths"].npu(),
            actual_seq_lengths_query=inputs["query_ends"].npu(),
            actual_seq_lengths_key=aslk.npu(),
            block_table=inputs["block_table"].npu(),
            layout_query="BSND",
            layout_key="PA_BSND",
            sparse_count=REFINE_COUNT,
        )


def test_long_history_non_identity_block_table_reuse_and_refine():
    """Verify >4096-token history, partial tail groups, and reversed block_table."""
    require_pivot_ops()
    block_size = 128
    kv_len = 4224  # > 4096, exercises grouped reuse and real top-2048 eviction
    q_len = 5  # group_size=4 -> 1 full group + 1 partial tail group of size 1
    num_blocks = kv_len // block_size
    torch.manual_seed(7)
    key = torch.randn(num_blocks, block_size, 1, 16, dtype=torch.bfloat16)
    query = torch.randn(q_len, 1, 16, dtype=torch.bfloat16)
    weights = torch.ones(q_len, 1, dtype=torch.float32)
    # Non-identity reversed physical block table
    block_table = torch.arange(num_blocks - 1, -1, -1, dtype=torch.int32).unsqueeze(0)

    coarse, aslk = torch.ops._C_ascend.npu_indexer_coarse_screen(
        query.npu(),
        weights.npu(),
        key.npu(),
        actual_seq_lengths_query=torch.tensor([q_len], dtype=torch.int32, device="npu"),
        actual_seq_lengths_key=torch.tensor([kv_len], dtype=torch.int32, device="npu"),
        block_table=block_table.npu(),
        coarse_count=COARSE_COUNT,
        has_window=1,
        group_size=4,
        proxy_mode=1,
        is_modify_localwindow=False,
    )
    assert coarse.shape == (q_len, COARSE_COUNT)
    refined = torch.ops._C_ascend.npu_indexer_refine(
        query.npu(),
        key.npu(),
        weights.npu(),
        coarse,
        sequence_lengths=torch.tensor([kv_len - 1, kv_len], dtype=torch.int32, device="npu"),
        actual_seq_lengths_query=torch.tensor([4, q_len], dtype=torch.int32, device="npu"),
        actual_seq_lengths_key=aslk,
        block_table=torch.cat([block_table, block_table], dim=0).npu(),
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=REFINE_COUNT,
        window_size=4,
    )
    assert refined.shape == (q_len, 1, REFINE_COUNT)
    for row in range(q_len):
        ids = valid_ids(refined[row, 0], REFINE_COUNT)
        assert len(ids) == REFINE_COUNT
        assert max(ids) < kv_len
            window_size=2,
        )
