# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec

from vllm_ascend.attention import gdn_attn_builder as worker
from vllm_ascend.patch.platform import patch_mamba_block_aligned_split as platform


def test_same_column_requires_a_scoped_cow_plan():
    geometry = (1152, 1800, 1792, 128, 640, 64)
    assert not platform._is_checkpoint_valid(*geometry)
    with platform.allow_gdn_cow_checkpoint():
        assert platform._is_checkpoint_valid(*geometry)
        assert not platform._is_checkpoint_valid(1152, 1800, 1791, 128, 640, 64)
    assert not platform._is_checkpoint_valid(*geometry)


@pytest.mark.parametrize("block_size", [640, 1152])
def test_scheduler_defers_to_native_mid_block_reuse(monkeypatch, block_size):
    # Both cases hit 1152. #66938 handles the 640 geometry, where the hit
    # is inside a block, but leaves the 1152 boundary case to Ascend.
    def native(start, end, position, hash_size, block, alignment):
        return (end + block - 1) // block - 2 >= start // block

    monkeypatch.setattr(platform, "_original_valid", native)
    config = SimpleNamespace(use_v2_model_runner=True, kv_transfer_config=None)
    sched = SimpleNamespace(
        mamba_has_prefill_checkpoint_blocks=True,
        mamba_partial_cache_hit=True,
        vllm_config=config,
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
        cache_config=SimpleNamespace(block_size=block_size),
        hash_block_size=128,
        num_hash_lookahead_tokens=0,
        mamba_prefill_checkpoint_alignment=64,
    )
    req = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=1800, num_tokens=1800)
    scope = platform._planned_cow.set({})
    try:
        expected = (1152, 1800, 1792) if block_size == 1152 else None
        assert platform.should_allow_scheduler_cow(sched, req, 648, 1152, 0) == expected
        assert not platform.should_allow_scheduler_cow(sched, req, 640, 1152, 0)
    finally:
        platform._planned_cow.reset(scope)


def test_unplanned_request_keeps_native_cache_bookkeeping(monkeypatch):
    calls = []
    monkeypatch.setattr(platform, "_original_add_local", lambda *args: calls.append("add"))
    monkeypatch.setattr(platform, "_original_apply_cow", lambda *args: calls.append("copy"))
    manager = SimpleNamespace(
        block_size=1152,
        req_to_blocks={"native": [object()]},
        _checkpoints={"native": (1792, 0)},
        _partial_hit_reqs={},
        num_cached_block={"native": 0},
    )
    scope = platform._planned_cow.set({"other": (1152, 1800, 1792)})
    try:
        platform._add_local_computed_blocks(manager, "native", (), 1152, 0)
        platform._apply_cow(manager, "native", 0, None, None)
    finally:
        platform._planned_cow.reset(scope)
    assert calls == ["add", "copy"]
    assert manager._partial_hit_reqs == {}
    assert manager.num_cached_block == {"native": 0}


def test_checkpoint_exports_only_to_a_new_request_cow_destination(monkeypatch):
    spec = MambaSpec(
        block_size=640,
        shapes=((4, 4),),
        dtypes=(torch.bfloat16,),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        mamba_cache_mode="align",
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(hash_block_size=128, cache_hit_alignment_tokens=128),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
    )
    monkeypatch.setattr(MambaPrefillCheckpointBuilder, "build", lambda *args: None)
    monkeypatch.setattr(worker, "async_tensor_h2d", torch.tensor)
    builder = worker.AscendMambaPrefillCheckpointBuilder(config, spec)
    starts = torch.tensor([0, 648, 1296])
    common = SimpleNamespace(
        req_idx=np.array([4, 1]),
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens_cpu_upper_bound=torch.tensor([1800, 1800]),
        block_table_tensor=torch.tensor([[0, 21, 26], [0, 12, 27]]),
    )
    new_request = SimpleNamespace(
        req_id="new",
        num_computed_tokens=1152,
        prompt_len=1800,
        prefill_token_ids=range(1800),
        block_ids=([0, 21, 26],),
    )
    step = SimpleNamespace(
        kv_cache_block_copies=[KVCacheBlockCopy(7, 21)],
        scheduled_new_reqs=[new_request],
        num_scheduled_tokens={"new": 648},
    )
    req_states = SimpleNamespace(index_to_req_id={1: "running"})
    groups = [SimpleNamespace(kv_cache_spec=spec)]
    assert builder.build(common, [0, 1]) is None
    with worker.track_gdn_cow_rows(step, req_states, groups):
        req_states.index_to_req_id[4] = "new"
        result = builder.build(common, [0, 1])
        assert result.offsets == [640, 0]
        assert result.state_indices[0].item() == 21
        assert result.state_indices[1].item() != 12
    step.kv_cache_block_copies = [KVCacheBlockCopy(7, 12)]
    with worker.track_gdn_cow_rows(step, req_states, groups):
        assert builder.build(common, [0, 1]) is None


@pytest.mark.parametrize(
    "block_size, hit, end, boundary",
    [(640, 1152, 1800, 1792), (1152, 1152, 1800, 1792), (1152, 1280, 2048, 1920)],
)
def test_allocator_preserves_the_cached_source_and_exact_checkpoint(block_size, hit, end, boundary):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash

    from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request

    init_none_hash(sha256)
    speculative = end == 2048
    attention = FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    gdn = MambaSpec(
        block_size=block_size,
        shapes=(1, 1),
        dtypes=(torch.float32,),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        mamba_cache_mode="align",
        num_speculative_blocks=3 if speculative else 0,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    groups = [
        KVCacheGroupSpec(["full"], attention, is_eagle_group=speculative),
        *(KVCacheGroupSpec([f"gdn-{i}"], gdn) for i in range(3 if speculative else 1)),
    ]
    manager = make_kv_cache_manager(
        kv_cache_config=KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=8192,
        enable_caching=True,
        dcp_world_size=1,
        scheduler_block_size=block_size,
        hash_block_size=128,
        use_eagle=speculative,
    )
    mamba = manager.coordinator.single_type_managers[1]
    assert mamba.cache_hit_alignment_tokens == 128
    assert mamba.has_prefill_checkpoint_blocks
    assert platform.supports_gdn_checkpoint_cow(mamba.kv_cache_spec)
    assert mamba._apply_cow.__func__ is platform._apply_cow
    shared = list(range(hit + 32))
    seed = make_request("seed", shared + [39999], 128, sha256)
    assert manager.allocate_slots(seed, len(shared) + 1) is not None
    manager.free(seed)
    manager.new_step_starts()

    prompt = shared + list(range(3000, 3000 + end - len(shared)))
    hot = make_request("hot", prompt, 128, sha256)
    hits, start, _ = manager.get_computed_blocks(hot)
    assert start == hit
    source = hits.blocks[1][-1]
    restored = (hit - 1) // block_size
    col = (end + block_size - 1) // block_size - 2
    skipped = col < restored
    if skipped:
        assert hits.blocks[1][col].is_null

    sched = SimpleNamespace(
        mamba_has_prefill_checkpoint_blocks=True,
        mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=False,
        vllm_config=SimpleNamespace(
            use_v2_model_runner=True,
            kv_transfer_config=None,
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
        ),
        kv_cache_config=manager.kv_cache_config,
        cache_config=SimpleNamespace(block_size=block_size),
        block_size=block_size,
        hash_block_size=128,
        use_eagle_block_drop=False,
        num_hash_lookahead_tokens=0,
        mamba_prefill_checkpoint_alignment=64,
    )
    token = platform._planned_cow.set({})
    try:
        # Call the real split decision and let it record the allocation plan.
        assert platform._mamba_block_aligned_split(sched, hot, end - start, start) == end - start
        assert platform._planned_cow.get()["hot"] == (hit, end, boundary)
        before = dict(mamba._checkpoints)
        mamba.get_num_blocks_to_allocate(
            "hot", end, hits.blocks[1], start, start, end, apply_admission_cap=True, prefill_end=end
        )
        assert mamba._checkpoints == before
        assert manager.allocate_slots(hot, end - start, start, hits) is not None
    finally:
        platform._planned_cow.reset(token)
    for gdn_manager in manager.coordinator.single_type_managers[1:]:
        assert gdn_manager._checkpoints.get("hot") == (boundary, col)
    rows = manager.get_blocks("hot").blocks
    assert all(row[col].block_hash_num_tokens == boundary for row in rows[1:])
    blocks = rows[1]
    checkpoint = blocks[col]
    running = blocks[(end - 1) // block_size]
    assert not checkpoint.is_null
    assert len({source.block_id, checkpoint.block_id, running.block_id}) == 3
    copies, retained = manager.take_kv_cache_block_copies()
    dst = blocks[restored] if skipped else checkpoint
    assert KVCacheBlockCopy(source.block_id, dst.block_id) in copies
    if skipped:
        assert dst.block_id == running.block_id
        assert all(copy.dst_block_id != checkpoint.block_id for copy in copies)
        assert worker._owns_checkpoint_page([b.block_id for b in blocks], hit, end, block_size, {dst.block_id})
        assert not worker._owns_checkpoint_page(
            [0, dst.block_id, running.block_id], hit, end, block_size, {dst.block_id}
        )
    manager.block_pool.free_blocks(retained)
    assert source.block_hash_num_tokens == hit
    assert checkpoint.block_hash_num_tokens == boundary
    manager.free(hot)
    manager.new_step_starts()

    replay = make_request("replay", prompt, 128, sha256)
    sibling = make_request("sibling", shared + list(range(4000, 4000 + end - len(shared))), 128, sha256)
    assert manager.get_computed_blocks(replay)[1] == boundary
    assert manager.get_computed_blocks(sibling)[1] == hit
