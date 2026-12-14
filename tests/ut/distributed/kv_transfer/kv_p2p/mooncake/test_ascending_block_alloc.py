# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.distributed.kv_events import KVCacheEvent
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeBaseConnector

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _init_hash_seed() -> None:
    init_none_hash(sha256)


def _make_request(request_id: str, token_ids: list[int], hash_block_size: int) -> Request:
    sampling_params = SamplingParams(max_tokens=1)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(hash_block_size, sha256),
    )


def _bind_pool(pool: BlockPool) -> None:
    scheduler = object.__new__(MooncakeBaseConnectorScheduler)
    scheduler.bind_gpu_block_pool(pool)


def test_bind_gpu_block_pool_sorts_only_bound_pool_instance() -> None:
    bound_pool = BlockPool(num_gpu_blocks=10, enable_caching=False, hash_block_size=16)
    unbound_pool = BlockPool(num_gpu_blocks=10, enable_caching=False, hash_block_size=16)
    _bind_pool(bound_pool)

    bound_first = bound_pool.get_new_blocks(8)
    unbound_first = unbound_pool.get_new_blocks(8)
    assert [b.block_id for b in bound_first] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert [b.block_id for b in unbound_first] == [1, 2, 3, 4, 5, 6, 7, 8]

    # SingleTypeKVCacheManager.free() frees in reverse order (suffix first).
    bound_pool.free_blocks(reversed(bound_first))
    unbound_pool.free_blocks(reversed(unbound_first))

    # Bound Mooncake pool restores ascending order; unbound pool keeps upstream LIFO order.
    assert [b.block_id for b in bound_pool.get_new_blocks(8)] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert [b.block_id for b in unbound_pool.get_new_blocks(8)] == [8, 7, 6, 5, 4, 3, 2, 1]


def test_bind_gpu_block_pool_preserves_eviction_priority_watchers_and_kv_events() -> None:
    block_size = 4
    bound_pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    unbound_pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    _bind_pool(bound_pool)

    req_a = _make_request("a", list(range(16)), block_size)
    req_b = _make_request("b", list(range(100, 112)), block_size)

    def run_workload(
        pool: BlockPool,
    ) -> tuple[list[int], list[bool], list[int], list[int], list[KVCacheEvent]]:
        reused_watched: list[int] = []
        blocks_a = pool.get_new_blocks(4)
        pool.cache_full_blocks(req_a, blocks_a, 0, 4, block_size, kv_cache_group_id=0)
        blocks_b = pool.get_new_blocks(3)
        pool.cache_full_blocks(req_b, blocks_b, 0, 3, block_size, kv_cache_group_id=0)

        # Drain initial BlockStored events so only eviction events are compared.
        pool.take_events()

        # Free req_a in reverse order (suffix blocks 4, 3 evicted before prefix 2, 1)
        # and unpin req_b with a reuse watcher.
        pool.free_blocks(reversed(blocks_a))
        pool.unpin_blocks(reversed(blocks_b), lambda blk: reused_watched.append(blk.block_id))

        # Partially allocate 2 blocks first to verify exact LRU victim selection
        # (blocks 4 and 3 evicted; prefix blocks 1, 2 and unpinned blocks still cached).
        partial = pool.get_new_blocks(2)
        all_hashes = (*req_a.block_hashes, *req_b.block_hashes)
        cached_after_partial = [pool.get_cached_block(h, kv_cache_group_ids=[0]) is not None for h in all_hashes]

        # Evict the remaining 5 blocks across cached prefix and unpinned segments.
        rest = pool.get_new_blocks(5)
        eviction_events = pool.take_events()
        return (
            [b.block_id for b in partial],
            cached_after_partial,
            [b.block_id for b in rest],
            reused_watched,
            eviction_events,
        )

    b_partial, b_hits, b_rest, b_watched, b_events = run_workload(bound_pool)
    u_partial, u_hits, u_rest, u_watched, u_events = run_workload(unbound_pool)

    # Partial eviction picks the exact same 2 suffix victims (blocks 3 and 4)
    # and keeps prefix blocks 1, 2 plus unpinned req_b cached.
    assert set(b_partial) == set(u_partial) == {3, 4}
    assert b_partial == [3, 4]
    assert u_partial == [4, 3]
    assert b_hits == u_hits == [True, True, False, False, True, True, True]

    # Remaining eviction matches exact victim set, watcher order, and KV removal events.
    assert set(b_rest) == set(u_rest)
    assert b_rest == sorted(u_rest)
    assert b_rest != u_rest
    assert b_watched == u_watched
    assert len(b_watched) == 3
    assert b_events == u_events
    assert len(b_events) > 0


def test_bind_gpu_block_pool_idempotent_and_multi_connector_shared_pool() -> None:
    pool = BlockPool(num_gpu_blocks=6, enable_caching=False, hash_block_size=16)
    mooncake_connector = object.__new__(MooncakeBaseConnector)
    mooncake_connector.connector_scheduler = object.__new__(MooncakeBaseConnectorScheduler)
    sibling_connector = Mock()

    kv_cache_manager = SimpleNamespace(block_pool=pool)
    # Simulate MultiConnector binding the same shared GPU BlockPool to sibling connectors.
    for connector in (mooncake_connector, sibling_connector):
        connector.bind_kv_cache_manager(kv_cache_manager)  # type: ignore[arg-type]

    sibling_connector.bind_kv_cache_manager.assert_called_once_with(kv_cache_manager)
    wrapped = pool.get_new_blocks
    # Binding a second time is a no-op (no double-wrapping).
    mooncake_connector.bind_gpu_block_pool(pool)
    assert pool.get_new_blocks is wrapped

    assert pool.get_new_blocks(0) == []
    blocks = pool.get_new_blocks(4)
    pool.free_blocks(reversed(blocks))
    # Shared GPU pool returns ascending IDs for any consumer sharing the engine pool.
    assert [b.block_id for b in pool.get_new_blocks(4)] == [1, 2, 3, 4]


def test_bind_gpu_block_pool_noop_without_scheduler() -> None:
    pool = BlockPool(num_gpu_blocks=6, enable_caching=False, hash_block_size=16)
    worker_connector = object.__new__(MooncakeBaseConnector)
    worker_connector.connector_scheduler = None

    original_get_new_blocks = pool.get_new_blocks
    worker_connector.bind_gpu_block_pool(pool)
    assert pool.get_new_blocks == original_get_new_blocks
    assert not getattr(pool.get_new_blocks, "_mooncake_ascending_alloc", False)
