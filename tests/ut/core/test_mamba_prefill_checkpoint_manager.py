# SPDX-License-Identifier: Apache-2.0
import pickle
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_ascend.core.kv_cache.mamba_prefill_checkpoint_manager import (
    MambaPrefillCheckpointManager,
    MambaPrefillCheckpointPlan,
    MambaPrefillCheckpointStep,
)
from vllm_ascend.worker.v2.input_batch import align_mamba_prefill_checkpoints


def plan(request_id, group_ids, position, start=1280, end=2048):
    return MambaPrefillCheckpointPlan(
        request_id,
        start,
        end,
        position,
        tuple(SimpleNamespace(kv_cache_group_id=group_id, block_size=1152) for group_id in group_ids),
    )


def test_prefill_checkpoint_is_serialized_and_published_only_after_completion():
    pool = BlockPool(8, enable_caching=True, hash_block_size=128)
    pages = MambaPrefillCheckpointManager(pool)
    initial_free = pool.get_num_free_blocks()
    group_sizes = {1: 1152, 2: 1152, 3: 1152}
    request = SimpleNamespace(
        request_id="prefill",
        block_hashes=[i.to_bytes(32, "little") for i in range(15)],
    )
    key = request.block_hashes[-1]

    reservation = pages.reserve(plan(request.request_id, group_sizes, 1920))
    assert {group.kv_cache_group_id for group in reservation.plan.groups} == group_sizes.keys()
    assert len({block.block_id for block in reservation.blocks}) == len(group_sizes)
    assert pool.get_num_free_blocks() == initial_free - len(group_sizes)
    assert pool.get_cached_block(key, list(group_sizes)) is None

    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens[request.request_id] = 768
    step = MambaPrefillCheckpointStep(reservations=[reservation])
    output.mamba_prefill_checkpoints, retained = pages.take_mamba_prefill_checkpoints(step, output.num_scheduled_tokens)
    assert pages.take_mamba_prefill_checkpoints(step, output.num_scheduled_tokens) == ({}, [])
    wire = pickle.loads(pickle.dumps(output)).mamba_prefill_checkpoints
    aligned = align_mamba_prefill_checkpoints(wire, ["other", request.request_id])
    assert aligned == {gid: {1: (640, block.block_id)} for gid, block in zip(group_sizes, reservation.blocks)}
    assert align_mamba_prefill_checkpoints(wire, ["other"]) is None
    assert retained == [reservation]

    pages.finish(reservation, request)
    cached = pool.get_cached_block(key, list(group_sizes))
    assert cached is not None
    assert [block.block_id for block in cached] == [block.block_id for block in reservation.blocks]
    assert all(block.ref_cnt == 0 for block in cached)
    assert pool.get_num_free_blocks() == initial_free

    reused = pool.get_new_blocks(initial_free)
    assert pool.get_cached_block(key, list(group_sizes)) is None
    pool.free_blocks(reused)


def test_prefill_checkpoint_admission_is_all_or_nothing_and_cancellation_does_not_publish():
    pool = BlockPool(3, enable_caching=True, hash_block_size=128)
    pages = MambaPrefillCheckpointManager(pool)
    initial_free = pool.get_num_free_blocks()
    assert initial_free == 2
    assert pages.reserve(plan("prefill", (1, 2, 3), 1792, 1152, 1800)) is None
    assert pool.get_num_free_blocks() == initial_free

    reservation = pages.reserve(plan("prefill", (1, 2), 1792, 1152, 1800))
    pages.finish(reservation)
    for block in reservation.blocks:
        assert block.ref_cnt == 0
        assert block.block_hash is None
    assert pool.get_num_free_blocks() == initial_free


def test_failed_publication_rolls_back_every_group(monkeypatch):
    pool = BlockPool(8, enable_caching=True, hash_block_size=128)
    pages = MambaPrefillCheckpointManager(pool)
    free = pool.get_num_free_blocks()
    request = SimpleNamespace(request_id="req", block_hashes=[bytes([i]) * 32 for i in range(15)])
    key = request.block_hashes[-1]
    reservation = pages.reserve(plan("req", (1, 2, 3), 1920))
    original = pool.cache_partial_block

    def fail_second(req, block, position, group_id, block_size):
        if group_id == 2:
            raise RuntimeError("test publication failure")
        return original(req, block, position, group_id, block_size)

    monkeypatch.setattr(pool, "cache_partial_block", fail_second)
    with pytest.raises(RuntimeError, match="test publication failure"):
        pages.finish(reservation, request)
    for group, block in zip(reservation.plan.groups, reservation.blocks):
        assert pool.get_cached_block(key, [group.kv_cache_group_id]) is None
        assert block.ref_cnt == 0
    assert pool.get_num_free_blocks() == free


def test_group_addresses_preserve_native_rows_and_do_not_gather_from_the_block_table(monkeypatch):
    from vllm_ascend.attention import mamba_checkpoint

    def host_tensor(data, *, dtype, device):
        return torch.tensor(data, dtype=dtype, device=device)

    monkeypatch.setattr(mamba_checkpoint, "async_tensor_h2d", host_tensor)
    pool = BlockPool(12, enable_caching=True, hash_block_size=128)
    pages = MambaPrefillCheckpointManager(pool)
    reservation = pages.reserve(plan("req", (1, 2, 3), 1920))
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
    for block in reservation.blocks:
        meta = mamba_checkpoint.bind_mamba_prefill_checkpoint_blocks(common, [0, 1], native, {0: (640, block.block_id)})
        assert meta.state_indices.tolist() == [block.block_id, 11]
        assert meta.checkpoint_offsets.tolist() == [640, 128]
        assert meta.block_cols is None
    assert native.state_indices.tolist() == [0, 11]
    block = reservation.blocks[0]
    dedicated = mamba_checkpoint.bind_mamba_prefill_checkpoint_blocks(common, [0, 1], None, {0: (640, block.block_id)})
    assert dedicated.state_indices.tolist() == [block.block_id, 0]
    assert dedicated.checkpoint_offsets.tolist() == [640, 0]
    with pytest.raises(RuntimeError, match="no reserved block"):
        mamba_checkpoint.bind_mamba_prefill_checkpoint_blocks(common, [0], None, {0: (640, 0)})
    pages.finish(reservation)


def test_stale_completion_after_preemption_does_not_touch_new_reservation():
    pool = BlockPool(6, enable_caching=True, hash_block_size=128)
    pages = MambaPrefillCheckpointManager(pool)
    free = pool.get_num_free_blocks()
    request = SimpleNamespace(request_id="req", block_hashes=[bytes([i]) * 32 for i in range(15)])
    key = request.block_hashes[-1]
    old = pages.reserve(plan("req", (1,), 1920))
    pages.cancel_request("req")
    new = pages.reserve(plan("req", (1,), 1920))
    assert old.blocks[0].block_id != new.blocks[0].block_id
    assert not pages.finish(old, request)
    assert pool.get_cached_block(key, [1]) is None
    assert pool.blocks[new.blocks[0].block_id].ref_cnt == 1
    assert pages.finish(new, request)
    assert pool.get_cached_block(key, [1])[0].block_id == new.blocks[0].block_id
    assert pool.get_num_free_blocks() == free


@pytest.mark.parametrize("backend", ["GDN_ATTN", "MAMBA2"])
def test_checkpoint_admission_uses_builder_capability(backend):
    from dataclasses import replace

    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_ascend.core.kv_cache_interface import AscendMambaSpec, with_mamba_checkpoint_targets
    from vllm_ascend.patch.platform.patch_mamba_manager import AscendMambaManager

    class TargetBuilder:
        supports_mamba_checkpoint_targets = True

    spec = MambaSpec(
        block_size=1152,
        shapes=((8,),),
        dtypes=(torch.float32,),
        mamba_type=MambaAttentionBackendEnum[backend],
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    manager = object.__new__(AscendMambaManager)
    manager.kv_cache_spec = with_mamba_checkpoint_targets(spec, object)
    assert manager.kv_cache_spec is spec
    assert not manager.supports_mamba_prefill_checkpoint(64)
    marked = with_mamba_checkpoint_targets(spec, TargetBuilder)
    assert isinstance(marked, AscendMambaSpec)
    manager.kv_cache_spec = with_mamba_checkpoint_targets(marked, object)
    assert not manager.supports_mamba_prefill_checkpoint(64)
    manager.kv_cache_spec = pickle.loads(pickle.dumps(replace(marked, page_size_padded=4096)))
    assert manager.kv_cache_spec.mamba_type == spec.mamba_type
    assert manager.supports_mamba_prefill_checkpoint(64)
    assert not manager.supports_mamba_prefill_checkpoint(128)
    disabled = replace(spec, num_prefill_checkpoint_blocks=0)
    assert with_mamba_checkpoint_targets(disabled, TargetBuilder) is disabled
