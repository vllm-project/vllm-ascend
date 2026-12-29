# SPDX-License-Identifier: Apache-2.0
"""CPU tests for target top-token TP argmax pair reduction."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
    pad_vocab_size,
)

from vllm_ascend.ops import vocab_parallel_embedding as vocab_mod
from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import (
    pack_local_argmax_pair,
    reduce_tp_argmax_pairs,
)
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, VocabParallelMode


@pytest.mark.parametrize("tp_size", [2, 4])
def test_argmax_pairs_match_ascend_nonfinite_and_signed_zero_order(tp_size: int) -> None:
    first = torch.tensor([float("nan"), 1.0, float("nan"), -0.0, 0.0, -0.0, 3.0])
    second = torch.tensor([float("inf"), float("nan"), float("nan"), 0.0, -0.0, -0.0, 3.0])
    shards = [first, second, *[torch.full_like(first, -float("inf")) for _ in range(tp_size - 2)]]
    local_indices = torch.zeros(first.shape[0], dtype=torch.int64)
    pairs = torch.cat(
        [pack_local_argmax_pair(scores[:, None].bfloat16(), local_indices, rank) for rank, scores in enumerate(shards)]
    )
    expected = torch.tensor([0, 1, 0, 1, 0, 0, 0])
    assert torch.equal(reduce_tp_argmax_pairs(pairs, tp_size), expected)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_argmax_pairs_nan_as_neg_inf_policy_matches_greedy_argmax(tp_size: int) -> None:
    nan_shard = torch.tensor([float("nan"), float("nan"), float("nan"), float("nan")])
    finite_shard = torch.tensor([-0.0, -1.0, float("-inf"), 0.0])
    shards = [nan_shard, finite_shard, *[torch.full_like(nan_shard, float("-inf")) for _ in range(tp_size - 2)]]
    local_indices = torch.zeros(nan_shard.shape[0], dtype=torch.int64)

    # greedy_argmax masks NaNs to -inf: an all-NaN shard must lose to finite
    # candidates and tie with real -inf shards, where the first rank wins.
    draft_pairs = torch.cat(
        [
            pack_local_argmax_pair(scores[:, None].bfloat16(), local_indices, rank, nan_as_neg_inf=True)
            for rank, scores in enumerate(shards)
        ]
    )
    assert torch.equal(reduce_tp_argmax_pairs(draft_pairs, tp_size), torch.tensor([1, 1, 0, 1]))

    # The default target policy keeps NaNs above all numbers, so rank 0 wins
    # every row.
    target_pairs = torch.cat(
        [pack_local_argmax_pair(scores[:, None].bfloat16(), local_indices, rank) for rank, scores in enumerate(shards)]
    )
    assert torch.equal(reduce_tp_argmax_pairs(target_pairs, tp_size), torch.tensor([0, 0, 0, 0]))


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("org_vocab_size", [1010, 248320])
def test_target_get_top_tokens_pair_matches_full_vocab(monkeypatch, tp_size: int, org_vocab_size: int) -> None:
    padded_vocab = pad_vocab_size(org_vocab_size, 64 * tp_size)
    shard_vocab = padded_vocab // tp_size
    rows = 8 if org_vocab_size > 2000 else 20
    torch.manual_seed(300 + tp_size + org_vocab_size)
    full_padded = torch.randn((rows, padded_vocab), dtype=torch.bfloat16)
    if tp_size >= 2:
        tie = torch.tensor(9.5, dtype=torch.bfloat16)
        full_padded[0, 5] = tie
        full_padded[0, shard_vocab + 3] = tie
        if padded_vocab > org_vocab_size:
            full_padded[1, org_vocab_size] = torch.tensor(50.0, dtype=torch.bfloat16)
    ref = torch.argmax(full_padded[:, :org_vocab_size], dim=-1).to(torch.int64)

    expected_pairs = []
    for rank in range(tp_size):
        shard = full_padded.split(shard_vocab, dim=-1)[rank].clone()
        processor = object.__new__(AscendLogitsProcessor)
        nn.Module.__init__(processor)
        processor.org_vocab_size = org_vocab_size
        processor.scale = 1
        processor.soft_cap = None
        head = SimpleNamespace(
            parallel_mode=VocabParallelMode.STANDARD,
            tp_size=tp_size,
            shard_indices=VocabParallelEmbedding._get_indices(
                padded_vocab, padded_vocab, org_vocab_size, org_vocab_size, rank, tp_size
            ),
        )
        processor._mask_outside_vocab(shard, head)
        pair = pack_local_argmax_pair(shard, torch.argmax(shard, dim=-1).to(torch.int64), rank * shard_vocab)
        expected_pairs.append(pair)

    for rank in range(tp_size):
        shard = full_padded.split(shard_vocab, dim=-1)[rank].clone()

        def all_gather(pair, dim, rank=rank):
            assert dim == 0
            assert pair.dtype == torch.int32
            assert torch.equal(pair, expected_pairs[rank])
            return torch.cat(expected_pairs, dim=0)

        monkeypatch.setattr(
            vocab_mod,
            "get_tp_group",
            lambda: SimpleNamespace(all_gather=all_gather, world_size=tp_size),
        )
        processor = object.__new__(AscendLogitsProcessor)
        nn.Module.__init__(processor)
        processor.org_vocab_size = org_vocab_size
        processor.scale = 1
        processor.soft_cap = None
        processor._apply_head = lambda lm_head, hidden_states, bias, rank=rank: (
            full_padded.split(shard_vocab, dim=-1)[rank].clone()
        )
        head = SimpleNamespace(
            parallel_mode=VocabParallelMode.STANDARD,
            tp_size=tp_size,
            shard_indices=VocabParallelEmbedding._get_indices(
                padded_vocab, padded_vocab, org_vocab_size, org_vocab_size, rank, tp_size
            ),
        )
        hidden = torch.zeros(rows, 4, dtype=torch.bfloat16)
        assert torch.equal(processor.get_top_tokens(head, hidden), ref)


def test_target_get_top_tokens_pair_fallbacks_and_empty(monkeypatch) -> None:
    sentinel = torch.tensor([123], dtype=torch.int64)
    fallback = MagicMock(return_value=sentinel)
    monkeypatch.setattr(LogitsProcessor, "get_top_tokens", fallback)

    def make_processor():
        processor = object.__new__(AscendLogitsProcessor)
        nn.Module.__init__(processor)
        processor.org_vocab_size = 16
        processor.scale = 1
        processor.soft_cap = None
        processor._apply_head = MagicMock(side_effect=AssertionError("fast path must not run"))
        return processor

    hidden = torch.zeros(2, 4)

    # Disabled rollback flag.
    monkeypatch.setenv("VLLM_ASCEND_DISABLE_TARGET_TOP_TOKENS_PAIR", "1")
    head = SimpleNamespace(parallel_mode=VocabParallelMode.STANDARD, tp_size=2)
    processor = make_processor()
    assert processor.get_top_tokens(head, hidden) is sentinel
    fallback.assert_called_once_with(head, hidden, None)
    fallback.reset_mock()
    monkeypatch.setenv("VLLM_ASCEND_DISABLE_TARGET_TOP_TOKENS_PAIR", "0")

    # Non-standard layout, TP1, bias, non-positive scale, missing shard metadata.
    for head, kwargs in (
        (SimpleNamespace(parallel_mode=VocabParallelMode.FINE_GRAINED, tp_size=2), {}),
        (SimpleNamespace(parallel_mode=VocabParallelMode.STANDARD, tp_size=1), {}),
        (
            SimpleNamespace(
                parallel_mode=VocabParallelMode.STANDARD,
                tp_size=2,
                shard_indices=SimpleNamespace(org_vocab_start_index=0),
            ),
            {"embedding_bias": torch.zeros(4)},
        ),
        (
            SimpleNamespace(
                parallel_mode=VocabParallelMode.STANDARD,
                tp_size=2,
                shard_indices=SimpleNamespace(org_vocab_start_index=0),
            ),
            {"scale": 0.0},
        ),
    ):
        processor = make_processor()
        if "scale" in kwargs:
            processor.scale = kwargs.pop("scale")
        bias = kwargs.pop("embedding_bias", None)
        assert processor.get_top_tokens(head, hidden, bias) is sentinel
        fallback.assert_called_once_with(head, hidden, bias)
        fallback.reset_mock()

    # Empty row batch avoids the head projection and collective.
    monkeypatch.setenv("VLLM_ASCEND_DISABLE_TARGET_TOP_TOKENS_PAIR", "0")
    fallback.reset_mock()
    processor = object.__new__(AscendLogitsProcessor)
    nn.Module.__init__(processor)
    processor.org_vocab_size = 16
    processor.scale = 1
    processor.soft_cap = None
    head = SimpleNamespace(
        parallel_mode=VocabParallelMode.STANDARD,
        tp_size=2,
        shard_indices=SimpleNamespace(org_vocab_start_index=0),
    )
    empty = processor.get_top_tokens(head, torch.empty(0, 4))
    assert empty.dtype == torch.int64 and empty.shape == (0,)
    fallback.assert_not_called()


@pytest.mark.parametrize(
    "tp_size, expected",
    [(2, [0, 4, 2]), (4, [0, 4, 8])],
)
def test_reduce_tp_argmax_pairs_accepts_noncontiguous_gather(tp_size: int, expected: list[int]) -> None:
    rows = 3
    keys = torch.tensor(
        [[5, 3, 7], [5, 4, 7], [1, 2, 9], [5, 0, 0]][:tp_size],
        dtype=torch.int32,
    )
    ids = torch.arange(tp_size * rows, dtype=torch.int32).reshape(tp_size, rows)
    # Slice a wider contiguous buffer so the [tp_size * rows, 2] view passed
    # to the fallback path is non-contiguous.
    storage = torch.zeros((tp_size * rows, 4), dtype=torch.int32)
    storage[:, 0] = keys.reshape(-1)
    storage[:, 1] = ids.reshape(-1)
    gathered = storage[:, :2]
    assert not gathered.is_contiguous()

    out = reduce_tp_argmax_pairs(gathered, tp_size)
    assert torch.equal(out, torch.tensor(expected, dtype=torch.int64))
