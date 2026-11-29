# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

from tests.ut.distributed.ascend_store.test_reuse_snapshot_blocks import worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta, SchedulerGvaReadLease


@pytest.mark.parametrize("end", [6, 7], ids=["aligned", "partial"])
@pytest.mark.parametrize("hash_count", [2, 3], ids=["late-hash", "published-hash"])
def test_scheduler_pins_only_worker_public_pages_and_worker_recovers_all_values(end, hash_count):
    w = worker()
    w.num_kv_cache_groups = 4
    w.grouped_block_size = [2] * 4
    w.hash_block_size = w.cache_transfer_granularity = 2
    w.cacheable_group_ids = [0, 1, 2, 3]
    w.group_uses_align_state = [False, True, False, False]
    w._reused_layers_by_group = {0: {0}, 1: {1}, 2: {2}}
    w.cache_coordinator = SimpleNamespace(
        attention_groups=[(SimpleNamespace(block_size=2, num_retained_tokens=4), [2], SlidingWindowManager)],
        load_mask=lambda *_: None,
    )
    w.token_database = w.cache_coordinator
    del w._compute_reachable_load_masks
    w._make_layerwise_full_key = lambda g, h: f"g{g}:{h}"
    ids = [[21, 22, 23, 24], [0, 0, 33, 34], [41, 0, 43, 44], [51, 52, 53, 54]]
    req = ReqMeta(
        "running",
        num_prompt_tokens=9,
        target_token_len=end,
        block_hashes=["h0", "h1", "h2"][:hash_count],
        block_ids_by_group=ids,
        block_ids_by_group_np=[np.array(v) for v in ids],
        load_spec=LoadSpec(end, end, True, layerwise_previous_step=True),
    )
    keys = {g: {i: f"private:{g}:{i}" for i in range(hash_count, 4)} for g in range(3)}
    w._snapshot_keys[req.req_id] = keys
    sched = object.__new__(LayerwiseKVPoolScheduler)
    sched.layerwise_offload = sched.use_eagle = True
    sched.cache_coordinator = w.cache_coordinator
    sched.dcp_size = 1
    sched.grouped_block_size = w.grouped_block_size
    sched.hash_block_size = 2
    sched.cacheable_group_ids = w.cacheable_group_ids
    sched._reused_group_ids = (0, 1, 2)
    sched.num_mamba_speculative_blocks_by_group = {1: 0}
    sched.dspark_prefix_keys = None
    sched._target_read_keys = lambda g, h: [w._make_layerwise_full_key(g, h)]

    expected = [list(range(3 + (end % 2))), [2 if end == 6 else 3], list(range(2, 3 + end % 2)), []]

    def is_public(i):
        return i < min(end // 2, hash_count)

    public = {f"g{g}:h{i}" for g, blocks in enumerate(expected) for i in blocks if is_public(i)}
    assert set(sched._scheduler_read_keys(SimpleNamespace(requests=[req]))) == public
    groups, worker_public = w._data_plane._plan_load_gvas_for_request(req)
    assert set(worker_public) == public
    assert [g.block_indices for g in groups] == expected

    # One public pin arrives from the scheduler. The worker must still resolve
    # remaining public pages, any unhashed full page, and the partial endpoint.
    values = {
        (f"g{g}:h{i}" if is_public(i) else keys[g][i]): 100 + 10 * g + i
        for g, blocks in enumerate(expected)
        for i in blocks
    }
    w.m_store.data.update(values)
    w.m_store.committed.update(values)
    pin = "g0:h0"
    w._scheduler_gva_read_lease = SchedulerGvaReadLease(1, {pin: (values[pin], 4096)}, float("inf"))
    w._data_plane._prepare_load_gvas([req])
    assert req.load_spec.can_load and pin not in w.m_store.queries
    for g, blocks in enumerate(expected):
        for i in blocks:
            if i == end // 2:
                assert req.partial_load_gva_per_group[g] == 100 + 10 * g + i
            else:
                assert req.load_block_gvas_by_group_np[g][i] == 100 + 10 * g + i
    assert set(req.load_keys) == set(values)
