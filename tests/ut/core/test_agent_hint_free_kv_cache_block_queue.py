# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time

from vllm_ascend.core.agent_hint.free_kv_cache_block_queue import (
    AgentHintFreeKVCacheBlockQueue,
    AgentHintKVCacheBlock,
)


def _block(block_id: int) -> AgentHintKVCacheBlock:
    return AgentHintKVCacheBlock(block_id=block_id)


def _ids(blocks) -> list[int]:
    return [block.block_id for block in blocks]


def _session_block(block_id: int, session: str = "session") -> AgentHintKVCacheBlock:
    block = _block(block_id)
    block._sessions.add(session)
    return block


def _ttl_block(block_id: int) -> AgentHintKVCacheBlock:
    block = _block(block_id)
    block._ttl_expire_at = time.monotonic() + 3600
    return block


def _assert_invariants(queue: AgentHintFreeKVCacheBlockQueue) -> None:
    blocks = queue.get_all_free_blocks()
    assert queue.num_free_blocks == len(blocks)
    assert _ids(queue.iter_blocks_after(None)) == _ids(blocks)

    previous = queue.fake_free_list_head
    for block in blocks:
        assert block.prev_free_block is previous
        assert previous.next_free_block is block
        previous = block
    assert previous.next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is previous

    zone_b = [block for block in blocks if block._zone_b_bucket >= 0]
    zone_c = [block for block in blocks if block._heap_index >= 0]
    zone_a = [block for block in blocks if block not in zone_b and block not in zone_c]
    assert blocks == zone_a + zone_b + zone_c
    assert queue.zone1_end is (zone_a[-1] if zone_a else None)
    assert queue.zone2_end is (zone_b[-1] if zone_b else None)
    assert queue.zone_c_end is (zone_c[-1] if zone_c else None)

    bucket_indexes = [block._zone_b_bucket for block in zone_b]
    assert bucket_indexes == sorted(bucket_indexes)
    for bucket_idx, tail in enumerate(queue.zone_b_bucket_ends):
        bucket = [block for block in zone_b if block._zone_b_bucket == bucket_idx]
        assert tail is (bucket[-1] if bucket else None)

    assert len(queue.zone_c_heap) == len(zone_c)
    assert sorted(_ids(queue.zone_c_heap)) == sorted(_ids(zone_c))
    for index, block in enumerate(queue.zone_c_heap):
        assert block._heap_index == index
        for child_idx in (2 * index + 1, 2 * index + 2):
            if child_idx < len(queue.zone_c_heap):
                assert block._ttl_expire_at <= queue.zone_c_heap[child_idx]._ttl_expire_at

    assert queue._cached_head is None or queue._cached_head in zone_a


def test_native_zone_a_priority_order_and_reset() -> None:
    initial = [_block(0), _block(1)]
    queue = AgentHintFreeKVCacheBlockQueue(initial)
    assert queue.popleft_n(2) == initial

    queue.prepend_n(initial)
    cached = [_block(2), _block(3)]
    queue.append_n(cached)
    assert queue._cached_head is cached[0]

    middle = _block(4)
    queue.insert_before_cached([middle])
    assert _ids(queue.get_all_free_blocks()) == [0, 1, 4, 2, 3]
    assert queue._cached_head is cached[0]

    evict_first = _block(5)
    queue.prepend_n([evict_first])
    assert _ids(queue.get_all_free_blocks()) == [5, 0, 1, 4, 2, 3]
    assert queue._cached_head is cached[0]

    queue.reset_cached_head()
    assert queue._cached_head is None
    queue.insert_before_cached([_block(6)])
    assert _ids(queue.get_all_free_blocks()) == [5, 0, 1, 4, 2, 3, 6]
    assert queue._cached_head is None
    _assert_invariants(queue)


def test_insertions_into_empty_zone_a_stay_before_zone_b_and_c() -> None:
    queue = AgentHintFreeKVCacheBlockQueue([])
    session = _session_block(0)
    ttl = _ttl_block(1)
    queue.append(session)
    queue.append(ttl)

    queue.insert_before_cached([_block(2), _block(3)])
    assert _ids(queue.get_all_free_blocks()) == [2, 3, 0, 1]
    assert queue.zone1_end.block_id == 3
    assert queue._cached_head is None

    queue.prepend_n([_block(4)])
    queue.append(_block(5))
    assert _ids(queue.get_all_free_blocks()) == [4, 2, 3, 5, 0, 1]
    assert queue._cached_head.block_id == 5

    queue.insert_before_cached([_block(6)])
    assert _ids(queue.get_all_free_blocks()) == [4, 2, 3, 6, 5, 0, 1]
    assert _ids(queue.iter_blocks_after(queue.zone1_end)) == [0, 1]
    _assert_invariants(queue)


def test_native_priority_never_overrides_session_or_ttl_protection() -> None:
    queue = AgentHintFreeKVCacheBlockQueue([])
    queue.prepend_n([_block(0)])

    session_blocks = [_session_block(1, "s1"), _session_block(2, "s2")]
    ttl_blocks = [_ttl_block(3), _ttl_block(4)]
    queue.prepend_n([session_blocks[0], ttl_blocks[0]])
    queue.insert_before_cached([session_blocks[1], ttl_blocks[1]])

    assert _ids(queue.get_all_free_blocks()) == [0, 1, 2, 3, 4]
    assert queue.zone1_end.block_id == 0
    assert queue._cached_head is None
    assert [block._zone_b_bucket for block in session_blocks] == [1, 1]
    assert sorted(_ids(queue.zone_c_heap)) == sorted(_ids(ttl_blocks))
    _assert_invariants(queue)

    # deprioritize_blocks() removes existing blocks before reinserting them.
    for block in [session_blocks[0], ttl_blocks[0]]:
        queue.remove(block)
    queue.insert_before_cached([session_blocks[0], ttl_blocks[0]])
    assert _ids(queue.get_all_free_blocks()) == [0, 2, 1, 4, 3]
    _assert_invariants(queue)


def test_cached_head_updates_for_pop_and_remove() -> None:
    queue = AgentHintFreeKVCacheBlockQueue([])
    uncached = _block(0)
    cached = [_block(1), _block(2), _block(3)]
    session = _session_block(4)
    ttl = _ttl_block(5)
    queue.prepend_n([uncached])
    queue.append_n(cached)
    queue.append(session)
    queue.append(ttl)

    assert queue.popleft() is uncached
    assert queue._cached_head is cached[0]
    assert queue.popleft() is cached[0]
    assert queue._cached_head is cached[1]

    queue.remove(cached[2])
    assert queue._cached_head is cached[1]
    assert queue.popleft_n(2) == [cached[1], session]
    assert queue._cached_head is None
    assert queue.get_all_free_blocks() == [ttl]
    _assert_invariants(queue)


def test_cached_head_updates_in_all_zone_a_fast_path() -> None:
    queue = AgentHintFreeKVCacheBlockQueue([])
    uncached = _block(0)
    cached = [_block(1), _block(2), _block(3)]
    queue.prepend_n([uncached])
    queue.append_n(cached)

    assert queue.popleft_n(1) == [uncached]
    assert queue._cached_head is cached[0]
    assert queue.popleft_n(1) == [cached[0]]
    assert queue._cached_head is cached[1]
    assert queue.popleft_n(2) == cached[1:]
    assert queue._cached_head is None
    _assert_invariants(queue)


def test_cached_head_updates_when_blocks_change_zones() -> None:
    queue = AgentHintFreeKVCacheBlockQueue([])
    uncached = _block(0)
    cached = [_block(1), _block(2)]
    session = _session_block(3)
    ttl = _ttl_block(4)
    queue.prepend_n([uncached])
    queue.append_n(cached)
    queue.append(session)
    queue.append(ttl)

    cached[0]._sessions.add("moved")
    queue.promote_to_zone_b(cached[0])
    assert queue._cached_head is cached[1]

    cached[1]._ttl_expire_at = time.monotonic() + 3600
    queue.promote_to_zone_c(cached[1])
    assert queue._cached_head is None
    assert _ids(queue.get_all_free_blocks()) == [0, 3, 1, 4, 2]

    cached[0]._sessions.clear()
    cached[0]._retained_sessions.clear()
    queue.promote_to_zone_a(cached[0])
    assert queue._cached_head is cached[0]
    assert _ids(queue.get_all_free_blocks()) == [0, 1, 3, 4, 2]
    _assert_invariants(queue)
