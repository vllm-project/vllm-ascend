# SPDX-License-Identifier: Apache-2.0
import pickle
from types import SimpleNamespace

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_ascend.core.gdn_checkpoint_pages import (
    GDNCheckpointPages,
    attach_checkpoint_targets,
    checkpoint_targets,
)


def test_sidecar_is_serialized_and_published_only_after_completion():
    pool = BlockPool(8, enable_caching=True, hash_block_size=128)
    pages = GDNCheckpointPages(pool)
    initial_free = pool.get_num_free_blocks()
    group_sizes = {1: 1152, 2: 1152, 3: 1152}
    request = SimpleNamespace(
        request_id="prefill",
        block_hashes=[i.to_bytes(32, "little") for i in range(15)],
    )
    key = request.block_hashes[-1]

    targets = pages.reserve(request.request_id, group_sizes, 1920)
    assert {target.group_id for target in targets} == group_sizes.keys()
    assert len({target.block_id for target in targets}) == len(group_sizes)
    assert pool.get_num_free_blocks() == initial_free - len(group_sizes)
    assert pool.get_cached_block(key, list(group_sizes)) is None

    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens[request.request_id] = 768
    attach_checkpoint_targets(output, targets)
    assert checkpoint_targets(pickle.loads(pickle.dumps(output))) == targets

    for target in targets:
        pages.complete(target, request)
    cached = pool.get_cached_block(key, list(group_sizes))
    assert cached is not None
    assert [block.block_id for block in cached] == [target.block_id for target in targets]
    assert all(block.ref_cnt == 0 for block in cached)
    assert pool.get_num_free_blocks() == initial_free

    reused = pool.get_new_blocks(initial_free)
    assert pool.get_cached_block(key, list(group_sizes)) is None
    pool.free_blocks(reused)


def test_sidecar_admission_is_all_or_nothing_and_cancellation_does_not_publish():
    pool = BlockPool(3, enable_caching=True, hash_block_size=128)
    pages = GDNCheckpointPages(pool)
    initial_free = pool.get_num_free_blocks()
    assert initial_free == 2
    assert pages.reserve("prefill", {1: 1152, 2: 1152, 3: 1152}, 1792) == ()
    assert pool.get_num_free_blocks() == initial_free

    targets = pages.reserve("prefill", {1: 1152, 2: 1152}, 1792)
    for target in targets:
        pages.complete(target, None)
        block = pool.blocks[target.block_id]
        assert block.ref_cnt == 0
        assert block.block_hash is None
    assert pool.get_num_free_blocks() == initial_free
