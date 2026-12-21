# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.fused_moe import force_eplb


def _make_moe_comm_method(*, ep_rank: int = 1):
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            ep_size=2,
            ep_rank=ep_rank,
            experts_per_token=2,
            num_logical_experts=8,
        )
    )


def test_build_round_robin_topk_returns_expected_ids():
    result = force_eplb._build_round_robin_topk(
        num_tokens=2,
        top_k=2,
        num_logical_experts=8,
        ep_size=2,
        ep_rank=1,
        device=torch.device("cpu"),
        dtype=torch.int32,
    )

    torch.testing.assert_close(result, torch.tensor([[6, 3], [7, 0]], dtype=torch.int32))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_tokens": 0}, "num_tokens must be positive"),
        ({"top_k": 0}, "top_k must be positive"),
        ({"ep_size": 0}, "ep_size must be positive"),
        ({"num_logical_experts": 7}, "num_logical_experts must be divisible"),
    ],
)
def test_build_round_robin_topk_rejects_invalid_shape(kwargs, message):
    params = {
        "num_tokens": 2,
        "top_k": 2,
        "num_logical_experts": 8,
        "ep_size": 2,
        "ep_rank": 0,
        "device": torch.device("cpu"),
        "dtype": torch.int32,
    }
    params.update(kwargs)

    with pytest.raises(ValueError, match=message):
        force_eplb._build_round_robin_topk(**params)


def test_get_force_eplb_topk_reuses_cached_table():
    moe_comm_method = _make_moe_comm_method()
    topk_ids = torch.empty((2, 2), dtype=torch.int32)

    extras = SimpleNamespace(moe_comm_method=moe_comm_method)
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        first = force_eplb.get_force_eplb_topk(topk_ids, num_logical_experts=8)
        second = force_eplb.get_force_eplb_topk(topk_ids, num_logical_experts=8)

    assert first is second
    assert len(moe_comm_method._force_eplb_topk_cache) == 1


@pytest.mark.parametrize(
    ("source_tokens", "top_k", "peak_to_mean", "expected_load"),
    [
        ([18, 30, 24, 24], 4, 1.25, [120, 88, 89, 87]),
        ([18, 30, 24, 24], 4, 1.5, [144, 80, 80, 80]),
        ([18, 30, 24, 24], 4, 2.0, [192, 64, 64, 64]),
        ([16] * 4, 6, 8 / 3, [256, 43, 43, 42]),
        ([3], 2, 1.5, [2, 2, 1, 1]),
    ],
)
def test_synthetic_routes_control_aggregate_rank_load(source_tokens, top_k, peak_to_mean, expected_load):
    load = torch.zeros(4, dtype=torch.int64)
    for ep_rank, num_tokens in enumerate(source_tokens):
        ids = force_eplb._build_round_robin_topk(
            num_tokens=num_tokens,
            top_k=top_k,
            num_logical_experts=16,
            ep_size=4,
            ep_rank=ep_rank,
            device=torch.device("cpu"),
            dtype=torch.int32,
            peak_to_mean=peak_to_mean,
        )
        sorted_ids = ids.sort(dim=1).values
        assert (sorted_ids.diff(dim=1) > 0).all()
        assert ((ids >= 0) & (ids < 16)).all()
        load += torch.bincount((ids // 4).flatten(), minlength=4)

    assert load.tolist() == expected_load


@pytest.mark.parametrize(("ep_size", "peak_to_mean"), [(1, 1.25), (4, 3.0)])
def test_synthetic_routes_reject_unreachable_ratio(ep_size, peak_to_mean):
    with pytest.raises(ValueError, match="exceeds the maximum"):
        force_eplb._build_round_robin_topk(
            num_tokens=16,
            top_k=6,
            num_logical_experts=16,
            ep_size=ep_size,
            ep_rank=0,
            device=torch.device("cpu"),
            dtype=torch.int32,
            peak_to_mean=peak_to_mean,
        )


def test_synthetic_routes_use_ratio_cache_key_and_share_gathered_routes():
    topk_ids = torch.empty((8, 2), dtype=torch.int32)
    comms = [_make_moe_comm_method(ep_rank=rank) for rank in range(2)]
    tables = []
    for comm in comms:
        extras = SimpleNamespace(moe_comm_method=comm)
        with patch.object(force_eplb, "_EXTRA_CTX", extras):
            balanced = force_eplb.get_force_eplb_topk(topk_ids, 8)
            skewed = force_eplb.get_force_eplb_topk(topk_ids, 8, peak_to_mean=1.5, replicated_tokens=True)
            repeated = force_eplb.get_force_eplb_topk(topk_ids, 8, peak_to_mean=1.5, replicated_tokens=True)
        assert (balanced < 4).sum() == 8
        assert (skewed < 4).sum() == 12
        assert repeated is skewed
        tables.append(skewed)
    torch.testing.assert_close(*tables)


def test_get_force_eplb_topk_returns_none_without_comm_method():
    topk_ids = torch.empty((2, 2))

    extras = SimpleNamespace(moe_comm_method=None)
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        result = force_eplb.get_force_eplb_topk(topk_ids, num_logical_experts=8)

    assert result is None


def test_get_force_eplb_topk_requires_forward_context():
    topk_ids = torch.empty((2, 2))

    with pytest.raises(AssertionError, match="Forward context is not set"):
        force_eplb.get_force_eplb_topk(topk_ids, num_logical_experts=8)


def test_redistribute_padding_topk_spreads_only_padding_rows():
    # Two source rows followed by eight identical zero-logit padding rows,
    # as DP alignment produces on an idle sequence-parallel shard.
    topk_ids = torch.tensor([[1, 2], [3, 4]] + [[0, 0]] * 8, dtype=torch.int32)
    original = topk_ids.clone()
    extras = SimpleNamespace(moe_comm_method=_make_moe_comm_method())
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        result = force_eplb.redistribute_padding_topk(topk_ids, num_source_tokens=2, num_logical_experts=8)

    # Padding rows are rewritten in place; source rows keep router values.
    assert result is topk_ids
    torch.testing.assert_close(result[:2], original[:2])
    padding_counts = torch.bincount(result[2:].flatten().to(torch.int64), minlength=8)
    assert padding_counts.tolist() == [2] * 8


def test_redistribute_padding_topk_preserves_shared_expert_columns():
    topk_ids = torch.tensor([[1, 2, 8]] + [[0, 0, 8]] * 8, dtype=torch.int32)
    original = topk_ids.clone()
    extras = SimpleNamespace(moe_comm_method=_make_moe_comm_method())
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        result = force_eplb.redistribute_padding_topk(
            topk_ids,
            num_source_tokens=1,
            num_logical_experts=8,
            num_shared_experts=1,
        )

    assert result is topk_ids
    torch.testing.assert_close(result[:1], original[:1])
    assert (result[1:, 2] == 8).all()
    padding_counts = torch.bincount(result[1:, :2].flatten().to(torch.int64), minlength=8)
    assert padding_counts.tolist() == [2] * 8


def test_redistribute_padding_topk_without_padding_or_comm_method_is_identity():
    topk_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    extras = SimpleNamespace(moe_comm_method=_make_moe_comm_method())
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        assert force_eplb.redistribute_padding_topk(topk_ids, num_source_tokens=2, num_logical_experts=8) is topk_ids

    padded = torch.tensor([[1, 2], [0, 0]], dtype=torch.int32)
    extras = SimpleNamespace(moe_comm_method=None)
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        assert force_eplb.redistribute_padding_topk(padded, num_source_tokens=1, num_logical_experts=8) is padded

    # A layout that cannot form a round-robin table keeps the router routes
    # instead of failing a forward that runs today.
    extras = SimpleNamespace(moe_comm_method=_make_moe_comm_method())
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        assert force_eplb.redistribute_padding_topk(padded, num_source_tokens=1, num_logical_experts=7) is padded


def test_force_eplb_topk_cache_evicts_oldest_beyond_cap():
    # Padding row counts vary per step; the table cache must stay bounded
    # instead of growing for the life of the process.
    moe_comm_method = _make_moe_comm_method()
    extras = SimpleNamespace(moe_comm_method=moe_comm_method)
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        with patch.object(force_eplb, "_FORCE_EPLB_TOPK_CACHE_MAX_ENTRIES", 2):
            with patch.object(force_eplb, "_is_stream_capturing", return_value=False):
                tables = [
                    force_eplb.get_force_eplb_topk(
                        torch.empty((num_tokens, 2), dtype=torch.int32), num_logical_experts=8
                    )
                    for num_tokens in (1, 2, 3)
                ]

    cache = moe_comm_method._force_eplb_topk_cache
    assert len(cache) == 2
    # The third insert crosses the cap and evicts the oldest table FIFO-style.
    assert all(table is not tables[0] for table in cache.values())
    assert any(table is tables[1] for table in cache.values())
    assert any(table is tables[2] for table in cache.values())


def test_force_eplb_topk_cache_never_evicts_captured_table():
    # A captured graph holds only the table's raw pointer, so a table touched
    # while capturing must stay pinned even if an eager forward built it and
    # later eager shapes push the cache past its cap.
    moe_comm_method = _make_moe_comm_method()
    extras = SimpleNamespace(moe_comm_method=moe_comm_method)
    with patch.object(force_eplb, "_EXTRA_CTX", extras):
        with patch.object(force_eplb, "_FORCE_EPLB_TOPK_CACHE_MAX_ENTRIES", 2):
            with patch.object(force_eplb, "_is_stream_capturing", return_value=False):
                captured = force_eplb.get_force_eplb_topk(
                    torch.empty((1, 2), dtype=torch.int32), num_logical_experts=8
                )
            # Capture hit on the eager-built table pins it before any overflow.
            with patch.object(force_eplb, "_is_stream_capturing", return_value=True):
                assert (
                    force_eplb.get_force_eplb_topk(torch.empty((1, 2), dtype=torch.int32), num_logical_experts=8)
                    is captured
                )
            with patch.object(force_eplb, "_is_stream_capturing", return_value=False):
                unpinned = force_eplb.get_force_eplb_topk(
                    torch.empty((2, 2), dtype=torch.int32), num_logical_experts=8
                )
                newest = force_eplb.get_force_eplb_topk(
                    torch.empty((3, 2), dtype=torch.int32), num_logical_experts=8
                )

    cache = moe_comm_method._force_eplb_topk_cache
    assert len(cache) == 2
    # The pinned table survives; the oldest unpinned one is evicted instead.
    assert any(table is captured for table in cache.values())
    assert all(table is not unpinned for table in cache.values())
    assert any(table is newest for table in cache.values())
