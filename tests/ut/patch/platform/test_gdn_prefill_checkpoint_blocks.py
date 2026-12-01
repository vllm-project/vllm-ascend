# SPDX-License-Identifier: Apache-2.0
import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_ascend.core.gdn_prefill_checkpoint_blocks import (
    GDNPrefillCheckpointGroup,
    GDNPrefillCheckpointBlocks,
    GDNPrefillCheckpointPlan,
)
from vllm_ascend.core.scheduler_output import attach_checkpoint_targets, checkpoint_targets


def plan(request_id, group_ids, position, start=1280, end=2048):
    return GDNPrefillCheckpointPlan(
        request_id, start, end, position,
        tuple(GDNPrefillCheckpointGroup(group_id, 1152) for group_id in group_ids),
    )


def test_prefill_checkpoint_is_serialized_and_published_only_after_completion():
    pool = BlockPool(8, enable_caching=True, hash_block_size=128)
    pages = GDNPrefillCheckpointBlocks(pool)
    initial_free = pool.get_num_free_blocks()
    group_sizes = {1: 1152, 2: 1152, 3: 1152}
    request = SimpleNamespace(
        request_id="prefill",
        block_hashes=[i.to_bytes(32, "little") for i in range(15)],
    )
    key = request.block_hashes[-1]

    targets = pages.reserve(plan(request.request_id, group_sizes, 1920))
    assert {target.group_id for target in targets} == group_sizes.keys()
    assert len({target.block_id for target in targets}) == len(group_sizes)
    assert pool.get_num_free_blocks() == initial_free - len(group_sizes)
    assert pool.get_cached_block(key, list(group_sizes)) is None

    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens[request.request_id] = 768
    attach_checkpoint_targets(output, targets)
    assert checkpoint_targets(pickle.loads(pickle.dumps(output))) == targets

    pages.finish(request.request_id, request)
    cached = pool.get_cached_block(key, list(group_sizes))
    assert cached is not None
    assert [block.block_id for block in cached] == [target.block_id for target in targets]
    assert all(block.ref_cnt == 0 for block in cached)
    assert pool.get_num_free_blocks() == initial_free

    reused = pool.get_new_blocks(initial_free)
    assert pool.get_cached_block(key, list(group_sizes)) is None
    pool.free_blocks(reused)


def test_prefill_checkpoint_admission_is_all_or_nothing_and_cancellation_does_not_publish():
    pool = BlockPool(3, enable_caching=True, hash_block_size=128)
    pages = GDNPrefillCheckpointBlocks(pool)
    initial_free = pool.get_num_free_blocks()
    assert initial_free == 2
    assert pages.reserve(plan("prefill", (1, 2, 3), 1792, 1152, 1800)) == ()
    assert pool.get_num_free_blocks() == initial_free

    targets = pages.reserve(plan("prefill", (1, 2), 1792, 1152, 1800))
    pages.finish("prefill")
    for target in targets:
        block = pool.blocks[target.block_id]
        assert block.ref_cnt == 0
        assert block.block_hash is None
    assert pool.get_num_free_blocks() == initial_free



def test_failed_publication_rolls_back_every_group(monkeypatch):
    pool = BlockPool(8, enable_caching=True, hash_block_size=128)
    pages = GDNPrefillCheckpointBlocks(pool)
    free = pool.get_num_free_blocks()
    request = SimpleNamespace(request_id="req", block_hashes=[bytes([i]) * 32 for i in range(15)])
    key = request.block_hashes[-1]
    targets = pages.reserve(plan("req", (1, 2, 3), 1920))
    original = pool.cache_partial_block

    def fail_second(req, block, position, group_id, block_size):
        if group_id == 2:
            raise RuntimeError("test publication failure")
        return original(req, block, position, group_id, block_size)

    monkeypatch.setattr(pool, "cache_partial_block", fail_second)
    with pytest.raises(RuntimeError, match="test publication failure"):
        pages.finish("req", request)
    for target in targets:
        assert pool.get_cached_block(key, [target.group_id]) is None
        assert pool.blocks[target.block_id].ref_cnt == 0
    assert pool.get_num_free_blocks() == free


def test_group_addresses_preserve_native_rows_and_do_not_gather_from_the_block_table(monkeypatch):
    from vllm_ascend.attention import gdn_attn_builder

    def host_tensor(data, *, dtype, device):
        return torch.tensor(data, dtype=dtype, device=device)

    monkeypatch.setattr(gdn_attn_builder, "async_tensor_h2d", host_tensor)
    pool = BlockPool(12, enable_caching=True, hash_block_size=128)
    pages = GDNPrefillCheckpointBlocks(pool)
    targets = pages.reserve(plan("req", (1, 2, 3), 1920))
    common = SimpleNamespace(
        query_start_loc=torch.tensor([0, 768, 1668]),
        query_start_loc_cpu=torch.tensor([0, 768, 1668]),
        seq_lens_cpu_upper_bound=torch.tensor([2048, 900]),
    )
    native = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([0, 128], dtype=torch.int32),
        state_indices=torch.tensor([0, 11], dtype=torch.int32),
        offsets=[0, 128],
        query_lens=[768, 900],
    )
    for target in targets:
        meta = gdn_attn_builder._bind_prefill_checkpoint_blocks(common, [0, 1], native, {0: target})
        assert meta.state_indices.tolist() == [target.block_id, 11]
        assert meta.checkpoint_offsets.tolist() == [640, 128]
        assert meta.block_cols is None
    assert native.state_indices.tolist() == [0, 11]
    target = targets[0]
    dedicated = gdn_attn_builder._bind_prefill_checkpoint_blocks(common, [0, 1], None, {0: target})
    assert dedicated.state_indices.tolist() == [target.block_id, 0]
    assert dedicated.checkpoint_offsets.tolist() == [640, 0]
    with pytest.raises(RuntimeError, match="no reserved block"):
        gdn_attn_builder._bind_prefill_checkpoint_blocks(common, [0], None, {0: replace(target, block_id=0)})
    pages.finish("req")
