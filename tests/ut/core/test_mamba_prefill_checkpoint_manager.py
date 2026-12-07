# SPDX-License-Identifier: Apache-2.0
from multiprocessing import Pipe
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_ascend.core.kv_cache.mamba_prefill_checkpoint_manager import (
    MambaPrefillCheckpointPlan,
    prepare_prefill_checkpoint,
    take_mamba_prefill_checkpoints,
)


def checkpoint_case():
    pool = BlockPool(8, enable_caching=True, hash_block_size=128)
    groups = tuple(
        SimpleNamespace(kv_cache_group_id=i, block_size=1152, block_pool=pool, cached_blocks_this_step=set())
        for i in (1, 2, 3)
    )
    manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=groups))
    request = SimpleNamespace(request_id="req", block_hashes=[i.to_bytes(32, "little") for i in range(15)])
    plan = MambaPrefillCheckpointPlan(request.request_id, 1280, 2048, 1920, groups)
    return pool, manager, request, plan


def test_checkpoint_registration_and_worker_handoff():
    pool, manager, request, plan = checkpoint_case()
    free = pool.get_num_free_blocks()
    prepare_prefill_checkpoint(plan, request)
    blocks = pool.get_cached_block(request.block_hashes[-1], [1, 2, 3])
    assert blocks is not None
    assert all(b.block_hash in g.cached_blocks_this_step for b, g in zip(blocks, plan.groups))
    assert pool.get_num_free_blocks() == free - len(blocks)
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens[request.request_id] = 768
    output.mamba_prefill_checkpoints, retained = take_mamba_prefill_checkpoints(manager, output.num_scheduled_tokens)
    assert retained == list(blocks)
    receiver, sender = Pipe(duplex=False)
    with receiver, sender:
        sender.send(output)
        wire = receiver.recv().mamba_prefill_checkpoints
    assert wire == {
        group.kv_cache_group_id: {"req": (640, block.block_id)} for group, block in zip(plan.groups, blocks)
    }
    assert take_mamba_prefill_checkpoints(manager, output.num_scheduled_tokens) == ({}, [])
    pool.free_blocks(retained)
    assert pool.get_num_free_blocks() == free


def test_same_step_checkpoint_hit_is_deferred():
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import MambaSpec

    pool, manager, request, plan = checkpoint_case()
    prepare_prefill_checkpoint(plan, request)
    group = plan.groups[0]
    group.kv_cache_spec = MambaSpec(block_size=1152, shapes=((8,),), dtypes=(torch.float32,))
    blocks = pool.get_cached_block(request.block_hashes[-1], [group.kv_cache_group_id])
    assert blocks is not None
    needed = MambaManager.get_num_blocks_to_allocate(group, "other", 2048, blocks, 1920, 1920, 2048)
    assert needed > pool.num_gpu_blocks
    take_mamba_prefill_checkpoints(manager, {})


def test_checkpoint_alignment_uses_worker_row():
    from vllm_ascend.worker.v2.input_batch import align_mamba_prefill_checkpoints

    assert align_mamba_prefill_checkpoints({2: {"req": (640, 7)}}, ["other", "req"]) == {2: {1: (640, 7)}}
    assert align_mamba_prefill_checkpoints({2: {"req": (640, 7)}}, ["other"]) is None


@pytest.mark.parametrize("fail_second", [False, True])
def test_undispatched_checkpoint_rollback(monkeypatch, fail_second):
    pool, manager, request, plan = checkpoint_case()
    free = pool.get_num_free_blocks()
    if fail_second:
        original = pool.cache_partial_block

        def cache(req, block, pos, group_id, size):
            if group_id == 2:
                raise RuntimeError("publication failed")
            return original(req, block, pos, group_id, size)

        monkeypatch.setattr(pool, "cache_partial_block", cache)
        with pytest.raises(RuntimeError, match="publication failed"):
            prepare_prefill_checkpoint(plan, request)
    else:
        prepare_prefill_checkpoint(plan, request)
    assert take_mamba_prefill_checkpoints(manager, {}) == ({}, [])
    for group in plan.groups:
        assert pool.get_cached_block(request.block_hashes[-1], [group.kv_cache_group_id]) is None
    assert pool.get_num_free_blocks() == free


def test_group_addresses_preserve_native_rows_and_do_not_gather_from_the_block_table(monkeypatch):
    from vllm_ascend.attention import mamba_checkpoint

    def host_tensor(data, *, dtype, device):
        return torch.tensor(data, dtype=dtype, device=device)

    monkeypatch.setattr(mamba_checkpoint, "async_tensor_h2d", host_tensor)
    pool = BlockPool(12, enable_caching=True, hash_block_size=128)
    blocks = pool.get_new_blocks(3)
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
    for block in blocks:
        meta = mamba_checkpoint.bind_mamba_prefill_checkpoint_blocks(common, [0, 1], native, {0: (640, block.block_id)})
        assert meta.state_indices.tolist() == [block.block_id, 11]
        assert meta.checkpoint_offsets.tolist() == [640, 128]
        assert meta.block_cols is None
    assert native.state_indices.tolist() == [0, 11]
    block = blocks[0]
    dedicated = mamba_checkpoint.bind_mamba_prefill_checkpoint_blocks(common, [0, 1], None, {0: (640, block.block_id)})
    assert dedicated.state_indices.tolist() == [block.block_id, 0]
    assert dedicated.checkpoint_offsets.tolist() == [640, 0]
    with pytest.raises(RuntimeError, match="no reserved block"):
        mamba_checkpoint.bind_mamba_prefill_checkpoint_blocks(common, [0], None, {0: (640, 0)})
    pool.free_blocks(blocks)


@pytest.mark.parametrize(
    ("backend", "pages", "expected"),
    [("GDN_ATTN", 1, True), ("GDN_ATTN", 0, False), ("MAMBA2", 1, False), ("SHORT_CONV", 1, False)],
)
def test_detached_checkpoint_uses_native_mamba_spec(backend, pages, expected):
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_ascend.patch.platform.patch_kv_cache_coordinator import _supports_detached_checkpoint

    spec = MambaSpec(
        block_size=1152,
        shapes=((8,),),
        dtypes=(torch.float32,),
        mamba_type=MambaAttentionBackendEnum[backend],
        num_prefill_checkpoint_blocks=pages,
        prefill_checkpoint_alignment=64,
    )
    assert _supports_detached_checkpoint(spec) is expected
